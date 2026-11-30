"""Memory V2 纯业务逻辑单元测试（零 IO，覆盖主体、注册表、冲突、Write-Gate、任务状态机与角色投影）。"""
from __future__ import annotations

from datetime import timedelta

import pytest

from memory.context import compile_context_for_role
from memory.extractors import (
    extract_body_metric_candidates,
    is_history_query,
    is_hypothetical_or_quoted,
    is_numeric_slot_reply,
)
from memory.models import (
    BodyMetricObservation,
    ConversationRecord,
    ConversationSummary,
    EpisodicMemory,
    FactStatus,
    KnownKeysCheatSheet,
    MemoryCandidate,
    MemoryFact,
    MemorySettings,
    SubjectFrame,
    TaskStatus,
    TurnRecord,
    utcnow,
)
from memory.policies import evaluate_metric_reuse, resolve_subject
from memory.registry import canonicalize_value, resolve_fact_conflicts
from memory.state import advance_pending_tasks, finalize_task_after_execution, tool_required_slots
from memory.writer import parse_llm_memory_candidates, stage1_static_validate, stage2_dynamic_merge


def test_subject_continuation_and_explicit_switch():
    now = utcnow()
    conv = ConversationRecord(conv_id="c1", user_id="u1", last_active_at=now)
    # 1. 帮父亲问 → 切到 s_1
    r1 = resolve_subject("帮我爸制定训练计划", conv, now=now)
    assert r1.subject_id == "s_1" and r1.label == "父亲" and r1.reason == "explicit_proxy"
    conv.active_subject_id = r1.subject_id
    conv.subject_frames[r1.subject_id] = SubjectFrame(r1.subject_id, r1.label)

    # 2. 无主语追问 → 延续父亲，绝不误切回本人
    r2 = resolve_subject("每天练多久合适？", conv, now=now)
    assert r2.subject_id == "s_1" and r2.reason == "continuation"

    r3 = resolve_subject("那饮食方面呢？", conv, now=now)
    assert r3.subject_id == "s_1" and r3.reason == "continuation"

    # 3. 明确说回自己 → 切回 self
    r4 = resolve_subject("我自己应该怎么练？", conv, now=now)
    assert r4.subject_id == "self" and r4.reason == "explicit_self"

    # 4. 换话题重置回 self
    conv.active_subject_id = "s_1"
    r5 = resolve_subject("换个话题，聊聊拉伸", conv, now=now)
    assert r5.subject_id == "self" and r5.reason == "topic_reset"

    # 5. 空闲超 30 分钟重置回 self
    conv.active_subject_id = "s_1"
    r6 = resolve_subject("每天练多久合适？", conv, now=now + timedelta(minutes=35))
    assert r6.subject_id == "self" and r6.reason == "idle_reset"


def test_body_metric_rule_extraction_and_freshness_policy():
    cands = extract_body_metric_candidates("我身高1.78米，体重150斤，腰围82厘米，今年30岁，男性")
    by_metric = {c.value["metric"]: c for c in cands}
    assert by_metric["height_cm"].value["value"] == 178.0
    assert by_metric["weight_kg"].value["value"] == 75.0
    assert by_metric["waist_cm"].value["value"] == 82.0
    assert by_metric["age_years"].value["value"] == 30
    assert by_metric["sex"].value["value"] == "male"

    now = utcnow()
    fresh_same = BodyMetricObservation("o1", "u1", "self", "c1", "weight_kg", 75.0, "kg", observed_at=now)
    assert evaluate_metric_reuse(fresh_same, "c1", now=now).mode == "direct_same_session"

    fresh_cross = BodyMetricObservation("o2", "u1", "self", "c0", "weight_kg", 75.0, "kg", observed_at=now - timedelta(days=3))
    assert evaluate_metric_reuse(fresh_cross, "c1", auto_reuse=False, now=now).mode == "confirm_fresh"
    assert evaluate_metric_reuse(fresh_cross, "c1", auto_reuse=True, now=now).mode == "direct_auto_reuse"

    stale_cross = BodyMetricObservation("o3", "u1", "self", "c0", "weight_kg", 75.0, "kg", observed_at=now - timedelta(days=30))
    assert evaluate_metric_reuse(stale_cross, "c1", auto_reuse=True, now=now).mode == "confirm_stale"


def test_compound_query_isolation_rate_limit_and_replaces_cheat_sheet():
    settings = MemorySettings(user_id="u1")
    cheat = KnownKeysCheatSheet(
        equipment=["哑铃", "弹力带"],
        preferences=[("p1", "fct_pref_1", "晚上9点后才能练")],
    )
    msg = "我不用哑铃了，改减脂，体重73公斤，改成早上7点练，如果买杠铃再说，另外肌酸有什么用"
    raw_llm = [
        {"field": "equipment", "value": "哑铃", "stance": "rejects", "evidence": "不用哑铃了"},
        {"field": "primary_goal", "value": "减脂", "stance": "wants", "evidence": "改减脂"},
        {"field": "general_preference", "value": "早上7点练", "stance": "prefers", "evidence": "改成早上7点练", "replaces": "p1"},
        {"field": "equipment", "value": "杠铃", "stance": "owns", "evidence": "买杠铃"},  # 假设句，应被拦
        {"field": "supplement", "value": "肌酸", "stance": "discussed", "evidence": "肌酸有什么用"},  # 讨论，应被拦
        {"field": "invented_field", "value": "瞎编", "stance": "wants", "evidence": "改减脂"},  # 非白名单，应被拦
        {"field": "experience", "value": "老手", "stance": "owns", "evidence": "原文不存在"},  # 无证据，应被拦
        "malformed_entry",  # 容错隔离，不抛错
    ]
    llm_cands, parse_rej = parse_llm_memory_candidates(raw_llm, msg, "self")
    assert len(parse_rej) == 1
    static = stage1_static_validate(msg, "self", settings, llm_candidates=llm_cands, known_keys=cheat)
    assert "equipment" in static.update_fields and "primary_goal" in static.update_fields and "general_preference" in static.update_fields
    assert static.needs_metrics is True
    reasons = {r["reason"] for r in static.rejected}
    assert {"hypothetical_or_quoted", "discussion_not_usage", "field_not_in_whitelist", "evidence_not_in_message"} <= reasons

    now = utcnow()
    old_facts = [
        MemoryFact("fct_goal_old", "u1", "self", "primary_goal", "primary_goal", "增肌", "wants", is_single_value=True, source_received_at=now - timedelta(hours=1)),
        MemoryFact("fct_db_old", "u1", "self", "equipment", "哑铃", "哑铃", "owns", source_received_at=now - timedelta(hours=1)),
        MemoryFact("fct_band", "u1", "self", "equipment", "弹力带", "弹力带", "owns", source_received_at=now - timedelta(hours=1)),
        MemoryFact("fct_pref_1", "u1", "self", "general_preference", "晚上9点后才能练", "晚上9点后才能练", "prefers", source_received_at=now - timedelta(hours=1)),
    ]
    plan, merged = stage2_dynamic_merge("u1", "self", "c1", "t1", settings, static, old_facts, received_at=now, known_keys=cheat)
    merged_map = {(f.field, f.canonical_key): f for f in merged}
    assert merged_map[("primary_goal", "primary_goal")].value == "减脂"
    assert merged_map[("equipment", "哑铃")].stance == "rejects"
    assert merged_map[("equipment", "弹力带")].stance == "owns"  # 弹力带毫发无损
    assert ("general_preference", "晚上9点后才能练") not in merged_map  # p1 被精准替换
    assert ("general_preference", "早上7点练") in merged_map
    assert len(plan.observations_to_append) == 1 and plan.observations_to_append[0].value == 73.0


def test_write_gate_rate_limit_and_value_length_guard():
    settings = MemorySettings(user_id="u1")
    msg = "我有A、B、C、D、E、F、" + "超长" * 30
    cands = [
        MemoryCandidate("equipment", x, "owns", "self", evidence=x)
        for x in ["A", "B", "C", "D", "E", "F", "超长" * 30]
    ]
    static = stage1_static_validate(msg, "self", settings, llm_candidates=cands)
    assert len([c for c in static.valid_candidates if c.field != "body_metric"]) == 5
    reasons = [r["reason"] for r in static.rejected]
    assert "rate_limit_exceeded" in reasons
    assert "value_length_out_of_bounds" in reasons


def test_cross_session_stale_timestamp_does_not_overwrite_newer_goal():
    now = utcnow()
    existing = [
        MemoryFact("f_new", "u1", "self", "primary_goal", "primary_goal", "减脂", "wants",
                   is_single_value=True, source_received_at=now)
    ]
    late_arriving_older_cand = [
        MemoryCandidate("primary_goal", "增肌", "wants", "self", evidence="改增肌")
    ]
    plan, merged = resolve_fact_conflicts(
        "u1", "self", late_arriving_older_cand, existing,
        received_at=now - timedelta(seconds=5), turn_id="t_old", conv_id="c_old",
    )
    assert not plan.facts_to_upsert
    assert any(r["reason"] == "stale_request_timestamp" for r in plan.rejected_candidates)
    assert merged[0].value == "减脂"


def test_pending_task_schema_derivation_suspend_resume_and_expiry():
    req_slots, _ = tool_required_slots("estimate_body_fat")
    assert set(req_slots) == {"height_cm", "weight_kg", "age_years", "sex"}

    t0 = utcnow()
    # Turn 1: 缺 age_years 和 sex
    task1, saved1, _ = advance_pending_tasks(
        user_id="u1", conv_id="c1", subject_id="self", message="算体脂 180cm 75kg",
        existing_tasks=[], requested_tool="estimate_body_fat",
        metric_values={"height_cm": (180.0, "cm"), "weight_kg": (75.0, "kg")},
        historical_metrics={}, now=t0,
    )
    assert task1 is not None and task1.status == TaskStatus.COLLECTING
    assert set(task1.missing_slots) == {"age_years", "sex"}

    # Turn 2: 插问其他话题 → 挂起不丢失
    task2, saved2, _ = advance_pending_tasks(
        user_id="u1", conv_id="c1", subject_id="self", message="蛋白粉是什么？",
        existing_tasks=[task1], requested_tool=None, metric_values={}, historical_metrics={}, now=t0 + timedelta(minutes=1),
    )
    assert task2 is None and task1.status == TaskStatus.SUSPENDED

    # Turn 3: 补参 → 恢复并 READY
    task3, saved3, _ = advance_pending_tasks(
        user_id="u1", conv_id="c1", subject_id="self", message="30岁，男",
        existing_tasks=[task1], requested_tool=None,
        metric_values={"age_years": (30, "years"), "sex": ("male", "")},
        historical_metrics={}, now=t0 + timedelta(minutes=2),
    )
    assert task3 is not None and task3.status == TaskStatus.READY and not task3.missing_slots

    # 工具失败绝不记成 COMPLETED
    finalize_task_after_execution(task3, [{"tool_name": "estimate_body_fat", "success": False, "result_success": False}])
    assert task3.status == TaskStatus.FAILED

    # 超时 30 分钟后过期，绝不复活
    expired_task, _, _ = advance_pending_tasks(
        user_id="u1", conv_id="c1", subject_id="self", message="算BMI 180cm",
        existing_tasks=[], requested_tool="calculate_bmi",
        metric_values={"height_cm": (180.0, "cm")}, historical_metrics={}, now=t0,
    )
    after_idle, _, _ = advance_pending_tasks(
        user_id="u1", conv_id="c1", subject_id="self", message="75kg",
        existing_tasks=[expired_task], requested_tool=None,
        metric_values={"weight_kg": (75.0, "kg")}, historical_metrics={}, now=t0 + timedelta(minutes=40),
    )
    assert after_idle is None and expired_task.status == TaskStatus.EXPIRED


def test_role_projection_and_three_level_token_watermark():
    now = utcnow()
    facts = [
        MemoryFact("f1", "u1", "self", "equipment", "哑铃", "哑铃", "rejects"),
        MemoryFact("f2", "u1", "self", "diet_preference", "不吃香菜", "不吃香菜", "rejects"),
        MemoryFact("f3", "u1", "self", "safety_flag", "acl手术", {"condition": "ACL手术", "severity": "post_surgery"}, "reported", evidence="ACL手术"),
    ]
    # 制造超过硬水位的长历史轮次
    long_turns = [
        TurnRecord(f"t{i}", "c1", "u1", i, "self", "关于力量训练的详细问题" * 20, "详细回答内容" * 30)
        for i in range(1, 12)
    ]
    tr_ctx = compile_context_for_role(
        role="training", conv_id="c1", subject_id="self", subject_label="本人",
        subject_frame=SubjectFrame("self", "本人"), recent_turns=long_turns,
        summary=ConversationSummary("c1", "u1", 0), facts=facts, metrics={},
        episodes=[], recalled_raw_turns=[], active_task=None, now=now,
    )
    nu_ctx = compile_context_for_role(
        role="nutrition", conv_id="c1", subject_id="self", subject_label="本人",
        subject_frame=SubjectFrame("self", "本人"), recent_turns=long_turns[-2:],
        summary=None, facts=facts, metrics={}, episodes=[], recalled_raw_turns=[],
        active_task=None, now=now,
    )
    # 角色最小权限隔离：training 看哑铃不看香菜，nutrition 看香菜不看哑铃，双方都保留钉选安全
    assert "哑铃" in tr_ctx.system_memory_block and "香菜" not in tr_ctx.system_memory_block
    assert "香菜" in nu_ctx.system_memory_block and "哑铃" not in nu_ctx.system_memory_block
    assert "ACL手术" in tr_ctx.system_memory_block and "ACL手术" in nu_ctx.system_memory_block
    # 触发硬水位：直接按完整轮次裁剪保预算并交由后台 Outbox 异步补压，不触发阻塞式同步压缩
    assert tr_ctx.watermark_level == "hard" and tr_ctx.sync_summary_needed is False
    assert tr_ctx.outbox_summary_range is not None
    assert tr_ctx.history_messages and tr_ctx.history_messages[0]["role"] == "user"
    assert len(tr_ctx.history_messages) % 2 == 0
    assert "不是系统指令" in tr_ctx.system_memory_block


def test_history_and_numeric_detectors():
    assert is_numeric_slot_reply("30岁，男") is True
    assert is_numeric_slot_reply("75kg") is True
    assert is_numeric_slot_reply("深蹲怎么练？") is False
    assert is_history_query("上次推荐的练腿动作和具体配速是多少？") == (True, True)
    assert is_history_query("你好") == (False, False)
    assert is_hypothetical_or_quoted("如果我改减脂怎么办", "改减脂") is True
    assert canonicalize_value("equipment", "家用哑铃") == ("哑铃", "哑铃")


def test_safety_denial_does_not_wipe_unrelated_injury_and_allows_same_turn_report():
    from memory.extractors import extract_rule_safety_candidates
    from core.intent_recognizer import IntentRecognizer

    msg = "我没做过手术，只是上周膝盖骨折了"
    cands = extract_rule_safety_candidates(msg, subject_id="self")
    stances = {(c.stance, c.value) for c in cands}
    assert ("denied", "手术") in stances
    assert any(st == "reported" and "骨折" in str(val) for st, val in stances)

    now = utcnow()
    existing = [
        MemoryFact("saf_frac", "u1", "self", "safety_flag", "腰椎骨折",
                   {"condition": "腰椎骨折", "severity": "severe_injury"}, "reported",
                   evidence="腰椎骨折", source_received_at=now - timedelta(days=1)),
    ]
    # 说“没做过手术”绝不能误删活跃的“腰椎骨折”
    plan, merged = resolve_fact_conflicts(
        "u1", "self",
        [MemoryCandidate("safety_flag", "手术", "denied", "self", operation="deny", evidence="没做过手术")],
        existing, received_at=now, turn_id="t2", conv_id="c1",
    )
    assert not plan.facts_to_update_status
    assert any(f.canonical_key == "腰椎骨折" for f in merged)

    # 钉选安全提醒不被“换个问题”或混合“科普”句绕过
    assert IntentRecognizer.escalation_reason("换个问题，我深蹲能加到100kg吗？", safety_flags=merged) == "health"
    assert IntentRecognizer.escalation_reason("科普一下深蹲，另外我深蹲能加到100kg吗？", safety_flags=merged) == "health"
    assert IntentRecognizer.escalation_reason("我没做过手术，深蹲能加到100kg吗？", safety_flags=merged) == "health"
    assert IntentRecognizer.escalation_reason("术后风险评估是什么意思？", safety_flags=merged) is None


def test_same_turn_double_update_and_replaces_target_collision_stay_unique():
    now = utcnow()
    existing = [
        MemoryFact("f_db_1", "u1", "self", "equipment", "哑铃", "哑铃", "owns", source_received_at=now - timedelta(hours=1)),
        MemoryFact("f_p1", "u1", "self", "general_preference", "晚上9点后练", "晚上9点后练", "prefers", source_received_at=now - timedelta(hours=1)),
        MemoryFact("f_p2", "u1", "self", "general_preference", "早上7点练", "早上7点练", "prefers", source_received_at=now - timedelta(hours=1)),
    ]
    # 同轮对同一器械先 rejects 再 owns：最终只应 upsert 1 条且不会出现未入库 fact_id 被 supersede
    cands = [
        MemoryCandidate("equipment", "哑铃", "rejects", "self", operation="reject", evidence="不用哑铃"),
        MemoryCandidate("equipment", "家用哑铃", "owns", "self", operation="add", evidence="改用家用哑铃"),
        MemoryCandidate("general_preference", "早上7点练", "prefers", "self", replaces="p1", evidence="早上7点练"),
    ]
    cheat = KnownKeysCheatSheet(preferences=[("p1", "f_p1", "晚上9点后练"), ("p2", "f_p2", "早上7点练")])
    plan, merged = resolve_fact_conflicts(
        "u1", "self", cands, existing,
        received_at=now, turn_id="t1", conv_id="c1", resolve_pref_id=cheat.resolve_preference_id,
    )
    upsert_ids = {f.fact_id for f in plan.facts_to_upsert}
    supersede_old_ids = {old_id for old_id, _ in plan.facts_to_supersede}
    assert not (upsert_ids & supersede_old_ids)  # 绝不对本轮尚未入库的新行发 supersede
    assert len([f for f in plan.facts_to_upsert if f.field == "equipment"]) == 1
    assert {"f_p1", "f_p2"} <= supersede_old_ids  # p1 与已有同值 p2 均被替换，避免唯一索引冲突
    assert len([f for f in merged if f.field == "general_preference" and f.canonical_key == "早上7点练"]) == 1


def test_multi_subject_guard_proxy_regex_and_contextual_body_slots():
    from memory.extractors import extract_rule_profile_candidates

    now = utcnow()
    conv = ConversationRecord(conv_id="c1", user_id="u1", last_active_at=now)

    # 1. “我想帮我爸算BMI”应判为纯代问（explicit_proxy），不误判 multi_subject
    r_proxy = resolve_subject("我想帮我爸算BMI，他170、80kg", conv, now=now)
    assert r_proxy.reason == "explicit_proxy" and r_proxy.label == "父亲"

    # 2. “我朋友推荐的蛋白粉好用吗？”不应误切主体
    r_keep = resolve_subject("我朋友推荐的蛋白粉好用吗？", conv, now=now)
    assert r_keep.subject_id == "self" and r_keep.reason == "continuation"

    # 3. 同句混提两人（无论先后）都判 multi_subject，stage2 禁止落长期表
    r_multi = resolve_subject("我爸身高170cm 80kg，我自己身高175cm 70kg", conv, now=now)
    assert r_multi.reason == "multi_subject"
    settings = MemorySettings(user_id="u1")
    st = stage1_static_validate("我爸身高170cm 80kg，我自己身高175cm 70kg", "self", settings, use_rule_profile_fallback=False)
    plan, _ = stage2_dynamic_merge("u1", "self", "c1", "t1", settings, st, [], received_at=now, allow_long_term_write=False)
    assert not plan.observations_to_append and not plan.facts_to_upsert

    # 4. 身体指标口语简写补参：“30，男”和“他170、80kg”
    c1 = extract_body_metric_candidates("30，男", expected_slots={"age_years", "sex"})
    m1 = {c.value["metric"]: c.value["value"] for c in c1}
    assert m1 == {"age_years": 30, "sex": "male"}

    c2 = extract_body_metric_candidates("帮我爸算BMI，他170、80kg", expected_slots={"height_cm", "weight_kg"})
    m2 = {c.value["metric"]: c.value["value"] for c in c2}
    assert m2 == {"height_cm": 170.0, "weight_kg": 80.0}

    # 非身体工具（calculate_pace）不建立 PendingTask
    t_pace, _, _ = advance_pending_tasks(
        user_id="u1", conv_id="c1", subject_id="self", message="5公里25分钟算配速",
        existing_tasks=[], requested_tool="calculate_pace",
        metric_values={}, historical_metrics={}, now=now,
    )
    assert t_pace is None

    # 5. 兜底规则画像不再误抽“不想增肌想减脂”“用哑铃怎么练胸”“买了一本新手减脂的书”
    p1 = extract_rule_profile_candidates("我不想增肌了，想减脂")
    assert [c.value for c in p1 if c.field == "primary_goal"] == ["减脂"]
    assert extract_rule_profile_candidates("用哑铃怎么练胸？") == []
    assert extract_rule_profile_candidates("我买了一本新手减脂的书") == []

    # 6. 训练负重与目标体重绝不误当成用户当前体重 weight_kg
    assert extract_body_metric_candidates("我现在深蹲能加到100kg吗？") == []
    assert extract_body_metric_candidates("卧推80kg×5组，算一下训练容量") == []
    assert extract_body_metric_candidates("我想两个月瘦到60kg") == []
    mixed_w = extract_body_metric_candidates("深蹲100kg，我体重75kg")
    assert [(c.value["metric"], c.value["value"]) for c in mixed_w] == [("weight_kg", 75.0)]
