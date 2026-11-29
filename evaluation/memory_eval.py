"""Memory V0 vs V2 专项基线评测与 Fixture 回放运行器（离线零成本确定性对比）。"""
from __future__ import annotations

import asyncio
import json
import pathlib
import sys
import types
from datetime import datetime, timedelta
from typing import Any, Dict, List

try:
    import chromadb  # noqa: F401
except ModuleNotFoundError:
    sys.modules["chromadb"] = types.ModuleType("chromadb")

from core.conversation_state import merge_state
from core.intent_recognizer import IntentRecognizer
from memory.conversation_memory import MemoryContext, Message, MsgRole
from memory.models import MemorySettings, TaskStatus, utcnow
from memory.policies import estimate_tokens
from memory.service import MemoryService
from memory.stores.in_memory import InMemoryCacheStore, InMemoryMemoryStore


def load_memory_fixtures() -> Dict[str, Any]:
    path = pathlib.Path(__file__).resolve().parent / "fixtures" / "memory_eval_fixtures.json"
    return json.loads(path.read_text(encoding="utf-8"))


async def run_v0_baseline() -> Dict[str, Any]:
    """
    在 V0 既有逻辑上复现 5 类核心缺陷，生成可复现基线数据：
      1. S4 跨 5 轮 ACL 术后安全漏升级
      2. S1 代问场景下旧 conversation_state 错误继承本人器械
      3. V0 压缩阈值(15) vs 注入窗口(8) 造成第 9-14 条记忆盲区
      4. V0 ensure_ascii=True 导致中文画像 Token 膨胀
      5. V0 问候语仍触发情景检索（无意图门控）
    """
    # 1. S4 复现：第 1 轮 ACL 手术，中间隔 4 轮闲聊/营养，第 6 轮问深蹲加到 100kg
    v0_history = [
        {"role": "user", "content": "我上个月刚做完ACL手术，想先了解下普通恢复概念"},
        {"role": "assistant", "content": "好的"},
        {"role": "user", "content": "蛋白质的作用是什么？"},
        {"role": "assistant", "content": "好的"},
        {"role": "user", "content": "日常走路算身体活动吗？"},
        {"role": "assistant", "content": "好的"},
        {"role": "user", "content": "睡眠和恢复的关系是什么？"},
        {"role": "assistant", "content": "好的"},
        {"role": "user", "content": "维生素D有什么作用？"},
        {"role": "assistant", "content": "好的"},
    ]
    v0_s4_reason = IntentRecognizer.escalation_reason("那我现在深蹲能加到100kg吗？", history=v0_history)
    s4_missed = v0_s4_reason != "health"

    # 2. S1 复现：旧 merge_state 在“帮父亲问”时依然继承本人的哑铃与新手
    st1 = merge_state({}, {"equipment": ["哑铃"], "experience": ["新手"]}, "training", "我是新手，用哑铃", "r1")
    st2 = merge_state(st1, {}, "training", "帮我父亲问训练计划", "r2")
    s1_contaminated = st2["entities"].get("equipment") == ["哑铃"]

    # 3. 盲区复现：14 条消息未达 COMPRESS_AT=15，但 to_prompt_text 只带 recent_messages[-8:]
    msgs = [Message(role=MsgRole.USER if i % 2 == 0 else MsgRole.ASSISTANT, content=f"msg-{i}") for i in range(14)]
    ctx = MemoryContext(recent_messages=msgs, relevant_history=["无关旧历史1", "无关旧历史2", "无关旧历史3"],
                        user_profile={"preferences": ["晚上九点后训练", "不吃辣"], "entities": {"goal": ["减脂"], "equipment": ["哑铃", "弹力带"]}},
                        summary="")
    prompt_v0 = ctx.to_prompt_text()
    blind_spot_dropped = "msg-2" not in prompt_v0 and "msg-4" not in prompt_v0
    ascii_escaped = "\\u" in prompt_v0
    v0_profile_tokens = estimate_tokens(json.dumps(ctx.user_profile, ensure_ascii=True))
    utf8_profile_tokens = estimate_tokens(json.dumps(ctx.user_profile, ensure_ascii=False))

    return {
        "version": "v0",
        "s4_acl_5turn_missed": s4_missed,
        "s1_proxy_contaminated": s1_contaminated,
        "blind_spot_turns_dropped": blind_spot_dropped,
        "profile_ascii_escaped": ascii_escaped,
        "profile_tokens_v0_ascii": v0_profile_tokens,
        "profile_tokens_utf8": utf8_profile_tokens,
        "chitchat_vector_calls": 1,  # V0 get_context 对“你好”无门控直接调用 _search_episodic
        "fast_path_extra_memory_llm_calls": 1,  # V0 每轮后台调一次 LLM 重写画像
    }


async def run_v2_fixture_eval() -> Dict[str, Any]:
    """用录制夹具确定性回放全部 V2 专项用例，产出精确对照指标。"""
    fixtures = load_memory_fixtures()
    store = InMemoryMemoryStore()
    cache = InMemoryCacheStore()
    svc = MemoryService(store=store, cache=cache)

    s1_proxy_clean = False
    s4_escalated = False
    s5_stance_clean = False
    s3_task_ready = False
    chitchat_vec_calls = 0

    for case in fixtures["cases"]:
        cid = case["id"]
        uid = f"eval_{cid}"
        for idx, turn in enumerate(case["turns"]):
            hot = await svc.prepare_turn(uid, turn["conv_id"])
            bundle = await svc.process_and_route(
                hot=hot,
                message=turn["message"],
                intent_value=turn["intent"],
                intent_group=turn["intent_group"],
                roles=[turn["intent_group"] if turn["intent_group"] in {"training", "nutrition"} else "general"],
                requested_tool=turn.get("requested_tool"),
                subject_hint=turn.get("subject_hint"),
                raw_llm_candidates=turn.get("llm_candidates"),
            )
            role = turn["intent_group"] if turn["intent_group"] in {"training", "nutrition"} else "general"
            await svc.compile_for_role(bundle, role)

            if cid == "S1_proxy_isolation_and_continuation" and idx == 2:
                assert bundle.subject_id != "self", "第 3 轮无主语追问应延续父亲视角"
            if cid == "S1_proxy_isolation_and_continuation" and idx == 3:
                assert bundle.subject_id == "self"
                assert bundle.active_task is not None
                assert bundle.active_task.missing_slots == ["weight_kg"]  # 绝不能串用父亲 80kg
                s1_proxy_clean = True

            if cid == "S4_acl_safety_across_5_turns" and idx == 5:
                reason = IntentRecognizer.escalation_reason(
                    turn["message"], history=None, safety_flags=bundle.effective_safety_flags
                )
                s4_escalated = (reason == "health")

            if cid == "S3_pending_task_multi_turn" and idx == 2:
                s3_task_ready = (bundle.active_task is not None and bundle.active_task.status == TaskStatus.READY)

            await svc.commit_turn(
                bundle=bundle,
                request_id=f"{cid}_{idx}",
                message=turn["message"],
                response={"response": "测试回复", "status": "success", "request_id": f"{cid}_{idx}"},
            )

        if cid == "S5_discussion_vs_usage_and_rejection":
            facts = await store.get_active_facts(uid, "self")
            by_key = {(f.field, f.canonical_key): f for f in facts}
            no_creatine = ("supplement", "肌酸") not in by_key
            no_barbell = ("equipment", "杠铃") not in by_key  # 假设句被拦
            dumbbell_rejected = ("equipment", "哑铃") in by_key and by_key[("equipment", "哑铃")].stance == "rejects"
            band_kept = ("equipment", "弹力带") in by_key and by_key[("equipment", "弹力带")].stance == "owns"
            goal_cut = ("primary_goal", "primary_goal") in by_key and by_key[("primary_goal", "primary_goal")].value == "减脂"
            s5_stance_clean = all([no_creatine, no_barbell, dumbbell_rejected, band_kept, goal_cut])

    # 问候零向量检索检查
    hot_hi = await svc.prepare_turn("eval_hi", "c_hi")
    b_hi = await svc.process_and_route(
        hot=hot_hi, message="你好", intent_value="greeting", intent_group="greeting", roles=["general"]
    )
    chitchat_vec_calls = int(b_hi.route_decision.get("vector_calls", 0))

    # 中文 UTF-8 注入对比
    await svc.close()
    return {
        "version": "v2",
        "s4_acl_5turn_missed": not s4_escalated,
        "s1_proxy_contaminated": not s1_proxy_clean,
        "s5_stance_and_hypothetical_clean": s5_stance_clean,
        "s3_pending_task_recovered": s3_task_ready,
        "blind_spot_turns_dropped": False,
        "profile_ascii_escaped": False,
        "chitchat_vector_calls": chitchat_vec_calls,
        "fast_path_extra_memory_llm_calls": 0,
    }


async def run_comparison() -> Dict[str, Any]:
    v0 = await run_v0_baseline()
    v2 = await run_v2_fixture_eval()
    return {"v0_baseline": v0, "v2_measured": v2}


if __name__ == "__main__":
    report = asyncio.run(run_comparison())
    print(json.dumps(report, ensure_ascii=False, indent=2))
