"""Memory V2 端到端 HTTP 集成、故障注入、Outbox 恢复、缓存版本校对与 V0 vs V2 基线对比测试。"""
from __future__ import annotations

import asyncio
import json
import sys
import types
from collections import deque
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fakeredis.aioredis
import httpx
import pytest
import pytest_asyncio
from prometheus_client import CollectorRegistry

try:
    import chromadb
except ModuleNotFoundError:
    sys.modules["chromadb"] = types.ModuleType("chromadb")

import api.main as api
from agents.agent_orchestrator import (
    AgentOrchestrator,
    AgentType,
    BaseAgent,
    EscalationAgent,
    GeneralAgent,
    NutritionAgent,
    ResponseComposer,
    TrainingAgent,
)
from agents.tools import build_fitness_tools
from core.intent_recognizer import BusinessAnalysis, IntentCategory, IntentRecognizer, IntentResult, UrgencyLevel
from evaluation.memory_eval import run_comparison
from memory.consolidation import MemoryConsolidator
from memory.models import OutboxJob, OutboxStatus, utcnow
from memory.retrieval import EpisodeEmbedder
from memory.service import MemoryService
from memory.stores.in_memory import InMemoryMemoryStore
from memory.stores.redis_cache import RedisSessionCacheStore
from memory.worker import MemoryOutboxWorker
from monitor.performance_monitor import PerformanceMonitor
from tooling.tool_manager import MCPToolManager


def text_resp(text="回复完成", stop="end_turn"):
    return SimpleNamespace(content=[{"type": "text", "text": text}], stop_reason=stop)


def make_fake_embedder():
    async def _embed(text: str):
        vec = [0.0] * 1024
        for idx, ch in enumerate(text):
            vec[(ord(ch) + idx * 7) % 1024] += 1.0
        # 给“练腿/配速/深蹲”注入共同语义维，确保跨会话语义召回确定性命中
        if any(w in text for w in ("练腿", "深蹲", "配速", "5公里")):
            vec[0] += 10.0
        if any(w in text for w in ("蛋白粉", "乳清")):
            vec[1] += 10.0
        return vec

    return EpisodeEmbedder(embed_fn=_embed)


@pytest_asyncio.fixture
async def v2_app(monkeypatch):
    monkeypatch.setattr(BaseAgent, "_requires_retrieval", lambda self, req: False)
    monkeypatch.setenv("ECHOMIND_ENV", "development")
    monkeypatch.delenv("ECHOMIND_API_TOKENS", raising=False)

    store = InMemoryMemoryStore()
    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    cache = RedisSessionCacheStore(client=fake_redis)
    embedder = make_fake_embedder()
    consolidator = MemoryConsolidator(client=None, embedder=embedder)
    svc = MemoryService(store=store, cache=cache, consolidator=consolidator, embedder=embedder)

    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=text_resp())))
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch._pool = {
        AgentType.GENERAL: [GeneralAgent(client, "test-model")],
        AgentType.TRAINING: [TrainingAgent(client, "test-model")],
        AgentType.NUTRITION: [NutritionAgent(client, "test-model")],
        AgentType.ESCALATION: [EscalationAgent(client, "test-model")],
    }
    orch._composer = ResponseComposer(client, "test-model")
    orch._recent_tool_traces = deque(maxlen=200)
    rec = IntentRecognizer.__new__(IntentRecognizer)

    async def recognize(message, history=None, known_keys_hint="", enable_memory_extraction=False):
        if "你好" in message:
            return IntentResult(IntentCategory.GREETING, 0.99, UrgencyLevel.LOW, "greeting", {}, "hi", 0)
        if any(w in message for w in ("蛋白粉", "饮食", "肌酸", "吃")):
            cat, grp = IntentCategory.NUTRITION, "nutrition"
        else:
            cat, grp = IntentCategory.TRAINING, "training"
        return IntentResult(cat, 0.95, UrgencyLevel.LOW, grp, rec._extract_entities(message), "test", 0)

    orch.recognize_intent = AsyncMock(side_effect=recognize)
    manager = MCPToolManager(api_key="test")
    orch.set_shared_tools(build_fitness_tools(manager))

    registry = CollectorRegistry()
    monitor = PerformanceMonitor(orch, manager, registry=registry)
    svc.set_metrics_hook(monitor.record_memory_event)

    monkeypatch.setattr(api, "_memory_v2", svc)
    monkeypatch.setattr(api, "_memory", None)
    monkeypatch.setattr(api, "_orchestrator", orch)
    monkeypatch.setattr(api, "_profile_updater", None)
    monkeypatch.setattr(api, "_monitor", monitor)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        yield svc, store, cache, orch, client, http, registry
    await svc.close()


@pytest.mark.asyncio
async def test_v0_vs_v2_baseline_benchmark_proves_all_regressions_fixed():
    report = await run_comparison()
    v0, v2 = report["v0_baseline"], report["v2_measured"]
    # V0 真实复现出问题
    assert v0["s4_acl_5turn_missed"] is True
    assert v0["s1_proxy_contaminated"] is True
    assert v0["blind_spot_turns_dropped"] is True
    assert v0["profile_ascii_escaped"] is True
    # V2 全部清零并达标
    assert v2["s4_acl_5turn_missed"] is False
    assert v2["s1_proxy_contaminated"] is False
    assert v2["s5_stance_and_hypothetical_clean"] is True
    assert v2["s3_pending_task_recovered"] is True
    assert v2["blind_spot_turns_dropped"] is False
    assert v2["profile_ascii_escaped"] is False
    assert v2["chitchat_vector_calls"] == 0
    assert v2["fast_path_extra_memory_llm_calls"] == 0


@pytest.mark.asyncio
async def test_http_v2_acl_safety_across_5_turns_and_memory_api(v2_app):
    svc, store, cache, orch, model, http, registry = v2_app
    # Turn 1: 报告 ACL 术后
    r1 = await http.post("/chat", json={"message": "我上个月刚做完ACL手术，想先了解普通恢复概念", "user_id": "u_acl", "conv_id": "c_acl", "client_request_id": "t1"})
    assert r1.status_code == 200 and r1.json()["escalated"] is False

    # Turn 2-5: 插入 4 轮无关对话（老系统到第 5 轮就会丢掉第 1 轮手术信息）
    for i, msg in enumerate(["蛋白质有什么用？", "日常走路算运动吗？", "饮食怎么搭配？", "蛋白粉怎么喝？"], start=2):
        ri = await http.post("/chat", json={"message": msg, "user_id": "u_acl", "conv_id": "c_acl", "client_request_id": f"t{i}"})
        assert ri.status_code == 200

    # Turn 6: 问负重 → 必须命中钉选安全记忆并升级
    r6 = await http.post("/chat", json={"message": "我现在深蹲能加到100kg吗？", "user_id": "u_acl", "conv_id": "c_acl", "client_request_id": "t6"})
    assert r6.status_code == 200
    assert r6.json()["escalated"] is True
    assert r6.json()["agent_type"] == "escalation"

    # 查看记忆面板 API
    mem_resp = await http.get("/memory", params={"user_id": "u_acl"})
    assert mem_resp.status_code == 200
    data = mem_resp.json()
    assert any(f["field"] == "safety_flag" for f in data["facts"])

    # 修改设置 API
    upd = await http.put("/memory/settings", json={"user_id": "u_acl", "metric_auto_reuse": True})
    assert upd.status_code == 200 and upd.json()["settings"]["metric_auto_reuse"] is True

    # 查看 trace 包含记忆路由与注入元数据
    trace_resp = await http.get(f"/trace/tool/{r6.json()['request_id']}")
    assert trace_resp.status_code == 200 and trace_resp.json()["found"] is True
    assert "memory" in trace_resp.json()["trace"]


@pytest.mark.asyncio
async def test_redis_cache_version_mismatch_rebuilds_from_pg(v2_app):
    svc, store, cache, orch, model, http, _ = v2_app
    r1 = await http.post("/chat", json={"message": "我有哑铃，想增肌", "user_id": "u_cache", "conv_id": "c_cache", "client_request_id": "c1"})
    assert r1.status_code == 200

    # 模拟“PG 已提交、但 Redis 仍是旧版缓存”的故障（把缓存里的 version 篡改回 0）
    cached = await cache.get_session_cache("c_cache", user_id="u_cache")
    assert cached is not None and cached["version"] == 1
    cached["version"] = 0
    cached["recent_turns"] = []
    await cache.set_session_cache("c_cache", cached, user_id="u_cache")

    # 下一轮必须识别版本失配，回源 PG 重建（cache_hit=False 且不丢第 1 轮原文）
    hot = await svc.prepare_turn("u_cache", "c_cache")
    assert hot.cache_hit is False
    assert len(hot.recent_turns) == 1
    assert "哑铃" in hot.recent_turns[0].user_msg

    # 再下一轮版本匹配，直接命中缓存
    hot2 = await svc.prepare_turn("u_cache", "c_cache")
    assert hot2.cache_hit is True


@pytest.mark.asyncio
async def test_memory_epoch_fences_foreground_and_background_and_partial_delete_preserves_rest(v2_app):
    svc, store, cache, orch, model, http, _ = v2_app
    # 先写入两条事实：哑铃 + 弹力带
    await http.post("/chat", json={"message": "我有哑铃，也有弹力带", "user_id": "u_ep", "conv_id": "c_ep", "client_request_id": "e1"})
    mem = (await http.get("/memory", params={"user_id": "u_ep"})).json()
    fact_map = {f["canonical_key"]: f["fact_id"] for f in mem["facts"]}
    assert "哑铃" in fact_map and "弹力带" in fact_map

    # 模拟一个已经开始的在途前台请求（拿到旧 epoch=1）
    inflight_hot = await svc.prepare_turn("u_ep", "c_ep")
    assert inflight_hot.snapshot_epoch == 1
    inflight_bundle = await svc.process_and_route(
        hot=inflight_hot, message="我目标是力量", intent_value="training", intent_group="training", roles=["training"]
    )

    # 期间用户执行“局部删除哑铃”（epoch 1 -> 2）
    del_resp = await http.delete(f"/memory/{fact_map['哑铃']}", params={"user_id": "u_ep"})
    assert del_resp.status_code == 200 and del_resp.json()["memory_epoch"] == 2

    # 1. 验证局部删除绝不误隐藏未删除的“弹力带”！
    after_del = (await http.get("/memory", params={"user_id": "u_ep"})).json()
    remaining_keys = {f["canonical_key"] for f in after_del["facts"]}
    assert "弹力带" in remaining_keys and "哑铃" not in remaining_keys

    # 2. 验证在途前台请求（携带旧 epoch=1）提交时被写栅栏拦截，绝不复活/写脏
    _, fenced = await svc.commit_turn(
        bundle=inflight_bundle, request_id="late_fg", message="我目标是力量",
        response={"response": "ok", "status": "success", "request_id": "late_fg"},
    )
    assert fenced is True
    after_late = (await http.get("/memory", params={"user_id": "u_ep"})).json()
    assert not any(f["field"] == "primary_goal" for f in after_late["facts"])


@pytest.mark.asyncio
async def test_outbox_crash_reclaim_cursor_cas_episode_recall_and_raw_turn_lookup(v2_app):
    svc, store, cache, orch, model, http, _ = v2_app
    # 会话 1：短会话（仅 2 轮）聊练腿和 5 公里配速
    await http.post("/chat", json={"message": "我练腿深蹲时膝盖不舒服，5公里25分钟配速是多少？", "user_id": "u_ob", "conv_id": "c_old", "client_request_id": "o1"})
    await http.post("/chat", json={"message": "好的谢谢，我下次改用弹力带练腿", "user_id": "u_ob", "conv_id": "c_old", "client_request_id": "o2"})

    # 模拟会话空闲超 30 分钟 → 扫描入队 Episode 任务（短会话也能沉淀跨会话记忆）
    store.conversations["c_old"].last_active_at = utcnow() - timedelta(minutes=45)
    enqueued = await store.enqueue_idle_episode_jobs(idle_minutes=30)
    assert enqueued == 1

    # 模拟 Worker 1 领取后崩溃（状态停在 running 且租约已过期）
    job1 = await store.claim_outbox_job(lease_seconds=60)
    assert job1 is not None and job1.status == OutboxStatus.RUNNING and job1.claim_version == 1
    store.outbox[job1.event_id].lease_until = utcnow() - timedelta(seconds=10)

    # Worker 2 必须能成功回收超时的 running 任务并生成情景卡片
    worker = MemoryOutboxWorker(store, cache, svc.consolidator)
    assert await worker.process_one() is True
    assert store.outbox[job1.event_id].status == OutboxStatus.DONE
    assert len(store.episodes) == 1

    # 旧 Worker 1 复活尝试拿旧 claim_version=1 写回，必须被拒绝
    stale_ok = await store.complete_episode_job(
        event_id=job1.event_id, claim_version=1, expected_epoch=job1.epoch,
        episode=next(iter(store.episodes.values())),
    )
    assert stale_ok is False

    # 新会话 c_new：追问历史具体数字 → 向量命中情景卡片 + SQL 自动回查当年原文！
    hot_new = await svc.prepare_turn("u_ob", "c_new")
    bundle_new = await svc.process_and_route(
        hot=hot_new,
        message="上次聊练腿时我说的5公里具体配速是多少？",
        intent_value="training",
        intent_group="training",
        roles=["training"],
    )
    assert len(bundle_new.episodes) == 1
    assert len(bundle_new.recalled_raw_turns) >= 1
    assert any("5公里25分钟" in t.user_msg for t in bundle_new.recalled_raw_turns)

    compiled = await svc.compile_for_role(bundle_new, "training")
    assert "跨会话历史记忆" in compiled.system_memory_block
    assert "5公里25分钟" in compiled.system_memory_block


@pytest.mark.asyncio
async def test_db_timeout_graceful_degradation_for_general_knowledge(v2_app, monkeypatch):
    svc, store, cache, orch, model, http, _ = v2_app

    async def slow_facts(*args, **kwargs):
        await asyncio.sleep(5.0)
        return []

    svc.router._read_timeout_s = 0.05
    monkeypatch.setattr(store, "get_active_facts", slow_facts)

    # 数据库超时，普通科普问答自动优雅降级为无记忆直答（HTTP 200 不报错）
    resp = await http.post("/chat", json={"message": "深蹲主要练哪里？", "user_id": "u_deg", "conv_id": "c_deg", "client_request_id": "d1"})
    assert resp.status_code == 200
    trace = (await http.get(f"/trace/tool/{resp.json()['request_id']}")).json()["trace"]
    assert trace["memory"]["degraded"] is True


@pytest.mark.asyncio
async def test_outbox_summary_generation_and_truncation_safety(v2_app):
    svc, store, cache, orch, model, http, _ = v2_app
    for i in range(1, 5):
        await http.post("/chat", json={"message": f"第{i}轮训练问题深蹲怎么做", "user_id": "u_sum", "conv_id": "c_sum", "client_request_id": f"s{i}"})

    # 注入一条摘要 Outbox 任务
    job = OutboxJob(
        event_id="job_sum_1", user_id="u_sum", conv_id="c_sum", job_type="summarize",
        source_range="1-3", dedupe_key="summarize:c_sum:1-3", epoch=1,
    )
    store.outbox[job.event_id] = job
    worker = MemoryOutboxWorker(store, cache, svc.consolidator)
    assert await worker.process_one() is True

    summary = await store.get_summary("u_sum", "c_sum")
    assert summary is not None and summary.upto_turn_seq == 3
    assert store.conversations["c_sum"].summarized_upto == 3
    assert store.conversations["c_sum"].summary_version == 1
    # 原始对话底稿一字不删
    raw_all = await store.get_turns_in_range("u_sum", "c_sum", 1, 4)
    assert len(raw_all) == 4


@pytest.mark.asyncio
async def test_new_user_prompt_enables_memory_extraction_even_without_known_keys():
    captured_prompts = []

    async def fake_create(**kwargs):
        captured_prompts.append(kwargs["messages"][0]["content"])
        payload = json.dumps({
            "intent": "nutrition",
            "confidence": 0.95,
            "reasoning": "ok",
            "analysis": {
                "questions": [],
                "entities": {},
                "subject_hint": "self",
                "memory_candidates": [
                    {"field": "diet_preference", "value": "香菜", "stance": "rejects", "evidence": "我不吃香菜"}
                ],
            },
        }, ensure_ascii=False)
        return SimpleNamespace(content=[{"type": "text", "text": payload}])

    rec = IntentRecognizer.__new__(IntentRecognizer)
    rec.client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=fake_create)))
    rec.model, rec.threshold, rec._embedding_enabled = "test", 0.5, False
    rec._embedding = SimpleNamespace(enabled=False)
    rec._cache, rec._cache_expiries = {}, {}
    rec.cache_hits = rec.cache_misses = 0

    res = await rec.recognize("我不吃香菜", known_keys_hint="", enable_memory_extraction=True)
    assert captured_prompts
    assert "memory_candidates" in captured_prompts[0]
    assert "subject_hint" in captured_prompts[0]
    assert "不判断是否换人" not in captured_prompts[0]
    assert res.analysis is not None and len(res.analysis.memory_candidates) == 1


@pytest.mark.asyncio
async def test_health_setting_disabled_still_pins_in_session_and_profile_delete_preserves_health(v2_app):
    svc, store, cache, orch, model, http, _ = v2_app
    # 关闭长期 health 持久化开关
    r_set = await http.put("/memory/settings", json={"user_id": "u_hlth", "health": False})
    assert r_set.status_code == 200

    # Turn 1: 本人报告手术（应保留在本会话帧中，不落长期表）
    r1 = await http.post("/chat", json={"message": "我刚做完ACL手术，想先了解概念", "user_id": "u_hlth", "conv_id": "c_hlth", "client_request_id": "h1"})
    assert r1.status_code == 200
    assert not any(f["field"] == "safety_flag" for f in (await http.get("/memory", params={"user_id": "u_hlth"})).json()["facts"])

    # Turn 2: 同会话问负重 → 仍应从本人会话帧加载临时安全约束并触发升级
    r2 = await http.post("/chat", json={"message": "我现在深蹲能加到100kg吗？", "user_id": "u_hlth", "conv_id": "c_hlth", "client_request_id": "h2"})
    assert r2.status_code == 200 and r2.json()["escalated"] is True

    # 打开 health 开关，同时写入档案与伤病，验证 DELETE scope=profile 绝不误删 safety_flag
    await http.put("/memory/settings", json={"user_id": "u_hlth", "health": True})
    await http.post("/chat", json={"message": "我有哑铃，上个月刚做完ACL手术", "user_id": "u_hlth", "conv_id": "c_hlth2", "client_request_id": "h3"})
    del_prof = await http.delete("/memory", params={"user_id": "u_hlth", "scope": "profile"})
    assert del_prof.status_code == 200
    facts_after_prof = (await http.get("/memory", params={"user_id": "u_hlth"})).json()["facts"]
    assert any(f["field"] == "safety_flag" for f in facts_after_prof)
    assert not any(f["field"] == "equipment" for f in facts_after_prof)

    # scope=health 单独删除伤病记录
    del_hlth = await http.delete("/memory", params={"user_id": "u_hlth", "scope": "health"})
    assert del_hlth.status_code == 200
    assert not (await http.get("/memory", params={"user_id": "u_hlth"})).json()["facts"]


@pytest.mark.asyncio
async def test_db_outage_conservative_safety_and_degraded_commit_does_not_500(v2_app, monkeypatch):
    svc, store, cache, orch, model, http, _ = v2_app

    async def db_down(*args, **kwargs):
        raise RuntimeError("postgres unreachable")

    monkeypatch.setattr(store, "get_conversation_meta", db_down)
    monkeypatch.setattr(store, "commit_turn_atomic", db_down)

    # 1. PG 整库挂掉时，普通科普降级返回 200（不再在 commit_turn 报 500）且带降级头
    r_ok = await http.post("/chat", json={"message": "深蹲主要练哪里？", "user_id": "u_down", "conv_id": "c_down", "client_request_id": "down1"})
    assert r_ok.status_code == 200
    assert r_ok.headers.get("x-memory-degraded") == "true"

    # 2. PG 挂掉时，涉及个人负重安全评估必须保守拦截，不瞎答
    r_safe = await http.post("/chat", json={"message": "我现在深蹲能加到100kg吗？", "user_id": "u_down", "conv_id": "c_down", "client_request_id": "down2"})
    assert r_safe.status_code == 200
    assert r_safe.headers.get("x-memory-degraded") == "true"
    assert r_safe.json()["escalated"] is True
    assert "不可用" in r_safe.json()["response"]


@pytest.mark.asyncio
async def test_outbox_no_infinite_loop_after_episode_delete_proxy_only_and_embedding_retry(v2_app):
    svc, store, cache, orch, model, http, _ = v2_app
    # 1. 纯代问空闲会话不应被扫入 Episode 队列
    await http.post("/chat", json={"message": "帮我爸算一下训练安排", "user_id": "u_loop", "conv_id": "c_proxy", "client_request_id": "p1"})
    store.conversations["c_proxy"].last_active_at = utcnow() - timedelta(minutes=45)
    assert await store.enqueue_idle_episode_jobs(idle_minutes=30) == 0

    # 2. 本人对话生成卡片后被用户软删，再次扫描绝不再入队（防死循环烧钱）
    await http.post("/chat", json={"message": "我练腿深蹲配速25分钟", "user_id": "u_loop", "conv_id": "c_self", "client_request_id": "p2"})
    store.conversations["c_self"].last_active_at = utcnow() - timedelta(minutes=45)
    assert await store.enqueue_idle_episode_jobs(idle_minutes=30) == 1
    worker = MemoryOutboxWorker(store, cache, svc.consolidator)
    assert await worker.process_one() is True
    assert len(store.episodes) == 1

    await http.delete("/memory", params={"user_id": "u_loop", "scope": "episodes"})
    assert await store.enqueue_idle_episode_jobs(idle_minutes=30) == 0

    # 3. Embedding 临时失败必须重试（不标 done 写入空向量死卡片）
    async def broken_embed(_text: str):
        return None

    bad_embedder = EpisodeEmbedder(embed_fn=broken_embed)
    bad_consolidator = MemoryConsolidator(client=None, embedder=bad_embedder)
    await http.post("/chat", json={"message": "我今天跑了5公里", "user_id": "u_emb", "conv_id": "c_emb", "client_request_id": "e1"})
    store.conversations["c_emb"].last_active_at = utcnow() - timedelta(minutes=45)
    assert await store.enqueue_idle_episode_jobs(idle_minutes=30) == 1
    bad_worker = MemoryOutboxWorker(store, cache, bad_consolidator)
    assert await bad_worker.process_one() is True
    emb_job = next(j for j in store.outbox.values() if j.conv_id == "c_emb")
    assert emb_job.status == OutboxStatus.PENDING and emb_job.attempts == 1
    assert not any(ep.conv_id == "c_emb" for ep in store.episodes.values())


@pytest.mark.asyncio
async def test_redis_cache_isolates_different_users_with_same_conv_id(v2_app):
    svc, store, cache, orch, model, http, _ = v2_app
    await cache.set_session_cache("default", {"version": 1, "owner": "A"}, user_id="user_a")
    await cache.set_session_cache("default", {"version": 1, "owner": "B"}, user_id="user_b")
    assert (await cache.get_session_cache("default", user_id="user_a"))["owner"] == "A"
    assert (await cache.get_session_cache("default", user_id="user_b"))["owner"] == "B"


@pytest.mark.asyncio
async def test_empty_role_projection_does_not_leak_primary_context(v2_app):
    svc, store, cache, orch, model, http, _ = v2_app
    # 先给用户记一个仅训练可见的器械
    await http.post("/chat", json={"message": "我有哑铃", "user_id": "u_iso", "conv_id": "c_iso", "client_request_id": "i1"})
    # 再问一个纯营养问题，检验喂给 NutritionAgent 的消息里既没有泄露训练上下文也没有把历史哑铃塞进结构化实体
    model.messages.create.reset_mock()
    r2 = await http.post("/chat", json={"message": "蛋白粉怎么喝？", "user_id": "u_iso", "conv_id": "c_iso", "client_request_id": "i2"})
    assert r2.status_code == 200
    sent_messages = model.messages.create.call_args.kwargs["messages"]
    # 除了历史原文消息外，结构化记忆块和结构化实体块绝不能含“哑铃”
    non_history_blocks = [
        m["content"] for m in sent_messages
        if isinstance(m.get("content"), str) and (
            m["content"].startswith("[记忆背景数据]") or m["content"].startswith("[结构化实体]")
        )
    ]
    assert all("哑铃" not in b for b in non_history_blocks)


@pytest.mark.asyncio
async def test_multi_subject_never_contaminates_self_long_term_metrics(v2_app):
    svc, store, cache, orch, model, http, _ = v2_app
    # 同句同时提爸爸和自己（且“我自己”在后半句）：绝不能把爸爸的 170/80kg 写进本人长期观测表
    resp = await http.post("/chat", json={
        "message": "我爸身高170cm 80kg，我自己身高175cm 70kg，分别算一下BMI",
        "user_id": "u_multi",
        "conv_id": "c_multi",
        "client_request_id": "m1",
    })
    assert resp.status_code == 200
    mem = (await http.get("/memory", params={"user_id": "u_multi"})).json()
    assert mem["body_metrics"] == []
    assert mem["facts"] == []


@pytest.mark.asyncio
async def test_interrupted_body_fat_task_resumes_on_colloquial_reply_and_bridges_orchestrator(v2_app):
    from core.intent_recognizer import BusinessQuestion

    svc, store, cache, orch, model, http, _ = v2_app

    async def scripted_recognize(message, history=None, known_keys_hint="", enable_memory_extraction=False):
        if "体脂" in message:
            analysis = BusinessAnalysis(
                questions=(BusinessQuestion(message, "general", True, False, "calculation", "estimate_body_fat", "calc_1"),),
                entities={},
            )
            return IntentResult(IntentCategory.FITNESS_GENERAL, 0.95, UrgencyLevel.LOW, "fitness_general", {}, "calc", 0, analysis=analysis)
        if "蛋白粉" in message:
            return IntentResult(IntentCategory.NUTRITION, 0.95, UrgencyLevel.LOW, "nutrition", {}, "nut", 0)
        # 模拟第 3 轮只回“30，男”时，意图识别因历史滑窗丢失第 1 轮而返回低置信度 OTHER 且 analysis 为空
        return IntentResult(IntentCategory.OTHER, 0.3, UrgencyLevel.LOW, "other", {}, "unclear", 0, analysis=None)

    orch.recognize_intent = AsyncMock(side_effect=scripted_recognize)

    # Turn 1: 发起体脂计算（缺年龄、性别）
    r1 = await http.post("/chat", json={"message": "帮我算体脂率，我身高180cm，体重75kg", "user_id": "u_s3", "conv_id": "c_s3", "client_request_id": "s3_1"})
    assert r1.status_code == 200

    # Turn 2: 中途插问蛋白粉（挂起体脂任务）
    r2 = await http.post("/chat", json={"message": "顺便问下蛋白粉是什么？", "user_id": "u_s3", "conv_id": "c_s3", "client_request_id": "s3_2"})
    assert r2.status_code == 200

    # Turn 3: 口语简写“30，男” → 必须识别 age_years=30, sex=male、打通编排器调 estimate_body_fat，绝不被 OTHER 澄清拦住！
    tool_call_resp = SimpleNamespace(
        content=[{"type": "tool_use", "id": "tu_bf", "name": "estimate_body_fat", "input": {"task_id": "calc_1", "height_cm": 180, "weight_kg": 75, "age_years": 30, "sex": "male"}}],
        stop_reason="tool_use",
    )
    model.messages.create.side_effect = [tool_call_resp, text_resp("估算体脂率完成")]
    r3 = await http.post("/chat", json={"message": "30，男", "user_id": "u_s3", "conv_id": "c_s3", "client_request_id": "s3_3"})
    assert r3.status_code == 200
    data3 = r3.json()
    assert "estimate_body_fat" in data3["tools_used"]
    assert "你想先了解训练" not in data3["response"]


@pytest.mark.asyncio
async def test_proxy_session_metrics_reused_next_turn_and_cross_session_known_keys_always_fresh(v2_app):
    svc, store, cache, orch, model, http, _ = v2_app

    # 1. 代问对象第 1 轮给身高体重，第 2 轮算 BMI 应自动复用会话内临时指标
    hot1 = await svc.prepare_turn("u_px", "c_px")
    b1 = await svc.process_and_route(
        hot=hot1, message="我爸身高170cm，体重80kg", intent_value="fitness_general",
        intent_group="fitness_general", roles=["general"],
    )
    await svc.commit_turn(bundle=b1, request_id="px1", message="我爸身高170cm，体重80kg",
                          response={"response": "好的", "status": "success", "request_id": "px1"})

    hot2 = await svc.prepare_turn("u_px", "c_px")
    b2 = await svc.process_and_route(
        hot=hot2, message="帮他算一下BMI", intent_value="fitness_general",
        intent_group="fitness_general", roles=["general"], requested_tool="calculate_bmi",
    )
    assert b2.active_task is not None and b2.active_task.status.value == "READY"
    assert b2.active_task.slots["height_cm"].value == 170.0 and b2.active_task.slots["weight_kg"].value == 80.0

    # 2. 方案 A：小抄跨会话实时新鲜（窗口 A 缓存命中时也能立刻看到窗口 B 新加的器械）
    await http.post("/chat", json={"message": "我有哑铃", "user_id": "u_ks", "conv_id": "conv_a", "client_request_id": "ka1"})
    # 预热 conv_a 缓存
    hot_a1 = await svc.prepare_turn("u_ks", "conv_a")
    assert hot_a1.cache_hit is True and "哑铃" in hot_a1.known_keys.equipment

    # 窗口 B 新增弹力带
    await http.post("/chat", json={"message": "我买了弹力带", "user_id": "u_ks", "conv_id": "conv_b", "client_request_id": "kb1"})

    # 切回窗口 A（缓存依然命中），小抄必须立刻包含新加的“弹力带”
    hot_a2 = await svc.prepare_turn("u_ks", "conv_a")
    assert hot_a2.cache_hit is True
    assert {"哑铃", "弹力带"} <= set(hot_a2.known_keys.equipment)
