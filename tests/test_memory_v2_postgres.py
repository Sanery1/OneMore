"""真实 PostgreSQL (pgvector:pg16) + Redis 集成与故障注入测试。

当本机未启动 PostgreSQL/Redis 时自动 skip，不影响无依赖单测；
当 docker-compose 的 postgres + redis 运行时，完整验证 DDL、唯一索引、并发锁、
memory_epoch 写栅栏、Outbox SKIP LOCKED/超时回收/游标 CAS 与 pgvector 1024 维检索。
"""
from __future__ import annotations

import os
import pathlib
import uuid
from datetime import timedelta
from typing import List, Optional

import pytest
import pytest_asyncio

from memory.consolidation import MemoryConsolidator
from memory.models import (
    ConversationSummary,
    KnownKeysCheatSheet,
    MemoryCandidate,
    MemorySettings,
    OutboxJob,
    OutboxStatus,
    utcnow,
)
from memory.retrieval import EpisodeEmbedder
from memory.service import MemoryService
from memory.stores.postgres import PostgresMemoryStore
from memory.stores.protocols import ConcurrencyConflictError
from memory.stores.redis_cache import RedisSessionCacheStore
from memory.worker import MemoryOutboxWorker
from memory.writer import stage1_static_validate, stage2_dynamic_merge


def _load_dotenv_defaults() -> dict[str, str]:
    env_path = pathlib.Path(__file__).resolve().parents[1] / ".env"
    vals: dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def _pg_and_redis_urls() -> tuple[str, str]:
    file_env = _load_dotenv_defaults()
    pg_user = os.getenv("POSTGRES_USER") or file_env.get("POSTGRES_USER") or "echomind"
    pg_pass = os.getenv("POSTGRES_PASSWORD") or file_env.get("POSTGRES_PASSWORD") or "echomind123"
    pg_db = os.getenv("POSTGRES_DB") or file_env.get("POSTGRES_DB") or "echomind"
    pg_dsn = os.getenv("TEST_DATABASE_URL") or f"postgresql://{pg_user}:{pg_pass}@127.0.0.1:5432/{pg_db}"

    redis_pass = os.getenv("REDIS_PASSWORD") or file_env.get("REDIS_PASSWORD") or "echomind123"
    redis_url = os.getenv("TEST_REDIS_URL") or (
        f"redis://:{redis_pass}@127.0.0.1:6379/0" if redis_pass else "redis://127.0.0.1:6379/0"
    )
    return pg_dsn, redis_url


def _make_1024_embedder() -> EpisodeEmbedder:
    async def _embed(text: str) -> Optional[List[float]]:
        vec = [0.0] * 1024
        for idx, ch in enumerate(text):
            vec[(ord(ch) + idx * 11) % 1024] += 1.0
        if any(w in text for w in ("练腿", "深蹲", "配速", "5公里")):
            vec[0] += 12.0
        if any(w in text for w in ("蛋白粉", "乳清")):
            vec[1] += 12.0
        return vec

    return EpisodeEmbedder(embed_fn=_embed)


@pytest_asyncio.fixture
async def pg_env():
    pg_dsn, redis_url = _pg_and_redis_urls()
    store = PostgresMemoryStore(pg_dsn, min_size=1, max_size=4)
    cache = RedisSessionCacheStore(redis_url=redis_url)
    try:
        await store.init_schema()
        await cache._redis.ping()
    except Exception as ex:
        await store.close()
        await cache.close()
        pytest.skip(f"真实 PostgreSQL/Redis 不可达，跳过真库测试: {type(ex).__name__}: {ex}")

    embedder = _make_1024_embedder()
    consolidator = MemoryConsolidator(client=None, embedder=embedder)
    svc = MemoryService(store=store, cache=cache, consolidator=consolidator, embedder=embedder)
    created_users: List[str] = []
    created_convs: List[tuple[str, str]] = []

    def alloc_user(tag: str) -> str:
        uid = f"pgtest_{tag}_{uuid.uuid4().hex[:8]}"
        created_users.append(uid)
        return uid

    def alloc_conv(uid: str, tag: str) -> str:
        cid = f"pgconv_{tag}_{uuid.uuid4().hex[:8]}"
        created_convs.append((uid, cid))
        return cid

    try:
        yield svc, store, cache, alloc_user, alloc_conv
    finally:
        # 彻底清理本次测试产生的 PG 行与 Redis 键，保持用户本地数据库干净
        if created_users:
            pool = await store._ensure_pool()
            async with pool.acquire() as conn:
                for uid in created_users:
                    await conn.execute("DELETE FROM memory_outbox WHERE user_id = $1", uid)
                    await conn.execute("DELETE FROM episodic_memories WHERE user_id = $1", uid)
                    await conn.execute("DELETE FROM request_receipts WHERE user_id = $1", uid)
                    await conn.execute("DELETE FROM body_metric_observations WHERE user_id = $1", uid)
                    await conn.execute("DELETE FROM fact_events WHERE user_id = $1", uid)
                    await conn.execute("DELETE FROM memory_facts WHERE user_id = $1", uid)
                    await conn.execute("DELETE FROM task_states WHERE user_id = $1", uid)
                    await conn.execute("DELETE FROM conversations WHERE user_id = $1", uid)
                    await conn.execute("DELETE FROM users_memory_settings WHERE user_id = $1", uid)
        for uid, cid in created_convs:
            await cache.invalidate_session_cache(cid, user_id=uid)
        await svc.close()


@pytest.mark.asyncio
async def test_pg_atomic_commit_cache_rebuild_and_cross_session_known_keys(pg_env):
    svc, store, cache, alloc_user, alloc_conv = pg_env
    uid = alloc_user("cache")
    conv_a = alloc_conv(uid, "a")
    conv_b = alloc_conv(uid, "b")

    # 1. 在会话 A 写入器械 + 体重 + 幂等回执
    hot1 = await svc.prepare_turn(uid, conv_a)
    assert hot1.cache_hit is False
    b1 = await svc.process_and_route(
        hot=hot1,
        message="我有哑铃，体重75公斤",
        intent_value="training",
        intent_group="training",
        roles=["training"],
        raw_llm_candidates=[{"field": "equipment", "value": "哑铃", "stance": "owns", "evidence": "我有哑铃"}],
        use_rule_profile_fallback=False,
    )
    await svc.compile_for_role(b1, "training")
    ver, fenced = await svc.commit_turn(
        bundle=b1,
        request_id="req_pg_1",
        message="我有哑铃，体重75公斤",
        response={"response": "已记录", "status": "success", "request_id": "req_pg_1"},
    )
    assert ver == 1 and fenced is False

    # 验证幂等回执落盘
    receipt = await svc.get_turn_receipt(uid, conv_a, "req_pg_1")
    assert receipt is not None and receipt["message"] == "我有哑铃，体重75公斤"

    # 2. 命中真实 Redis 缓存
    hot2 = await svc.prepare_turn(uid, conv_a)
    assert hot2.cache_hit is True and len(hot2.recent_turns) == 1
    assert "哑铃" in hot2.known_keys.equipment

    # 3. 篡改 Redis 缓存版本模拟“PG 已提交、Redis 陈旧”故障 → 必须自动回源 PG 重建
    cached = await cache.get_session_cache(conv_a, user_id=uid)
    assert cached is not None
    cached["version"] = 0
    cached["recent_turns"] = []
    await cache.set_session_cache(conv_a, cached, user_id=uid)

    hot3 = await svc.prepare_turn(uid, conv_a)
    assert hot3.cache_hit is False and len(hot3.recent_turns) == 1
    assert "哑铃" in hot3.recent_turns[0].user_msg

    # 4. 跨窗口 B 新增弹力带 → 切回窗口 A（即使缓存命中）小抄也立刻包含弹力带
    hot_b = await svc.prepare_turn(uid, conv_b)
    b_b = await svc.process_and_route(
        hot=hot_b,
        message="买了弹力带",
        intent_value="training",
        intent_group="training",
        roles=["training"],
        raw_llm_candidates=[{"field": "equipment", "value": "弹力带", "stance": "owns", "evidence": "买了弹力带"}],
        use_rule_profile_fallback=False,
    )
    await svc.commit_turn(
        bundle=b_b, request_id="req_pg_b1", message="买了弹力带",
        response={"response": "好", "status": "success", "request_id": "req_pg_b1"},
    )
    hot_a_again = await svc.prepare_turn(uid, conv_a)
    assert hot_a_again.cache_hit is True
    assert {"哑铃", "弹力带"} <= set(hot_a_again.known_keys.equipment)

    # 5. 验证不同用户使用相同 conv_id 时 Redis 缓存隔离
    uid2 = alloc_user("other")
    await cache.set_session_cache("shared_default", {"owner": uid}, user_id=uid)
    await cache.set_session_cache("shared_default", {"owner": uid2}, user_id=uid2)
    try:
        assert (await cache.get_session_cache("shared_default", user_id=uid))["owner"] == uid
        assert (await cache.get_session_cache("shared_default", user_id=uid2))["owner"] == uid2
    finally:
        await cache.invalidate_session_cache("shared_default", user_id=uid)
        await cache.invalidate_session_cache("shared_default", user_id=uid2)


@pytest.mark.asyncio
async def test_pg_unique_indexes_same_turn_double_update_and_cross_session_timestamp_guard(pg_env):
    svc, store, cache, alloc_user, alloc_conv = pg_env
    uid = alloc_user("uniq")
    conv1 = alloc_conv(uid, "1")
    conv2 = alloc_conv(uid, "2")
    t0 = utcnow()

    # 预置：哑铃(owns) + 两个通用偏好 p1/p2 + 目标增肌
    h0 = await svc.prepare_turn(uid, conv1, now=t0)
    b0 = await svc.process_and_route(
        hot=h0,
        message="我有哑铃，想增肌，晚上9点后练，也可以早上7点练",
        intent_value="training",
        intent_group="training",
        roles=["training"],
        raw_llm_candidates=[
            {"field": "equipment", "value": "哑铃", "stance": "owns", "evidence": "我有哑铃"},
            {"field": "primary_goal", "value": "增肌", "stance": "wants", "evidence": "想增肌"},
            {"field": "general_preference", "value": "晚上9点后练", "stance": "prefers", "evidence": "晚上9点后练"},
            {"field": "general_preference", "value": "早上7点练", "stance": "prefers", "evidence": "早上7点练"},
        ],
        use_rule_profile_fallback=False,
        now=t0,
    )
    await svc.commit_turn(bundle=b0, request_id="u0", message="init", response={"response": "ok", "status": "success", "request_id": "u0"})

    # 1. 同轮对同一器械先 rejects 再 owns + replaces p1 与已有 p2 同值碰撞 → PG 唯一索引零报错！
    h1 = await svc.prepare_turn(uid, conv1, now=t0 + timedelta(seconds=10))
    p1_short = next(sid for sid, _, val in h1.known_keys.preferences if val == "晚上9点后练")
    b1 = await svc.process_and_route(
        hot=h1,
        message="不用哑铃，改用家用哑铃，以后统一早上7点练",
        intent_value="training",
        intent_group="training",
        roles=["training"],
        raw_llm_candidates=[
            {"field": "equipment", "value": "哑铃", "stance": "rejects", "evidence": "不用哑铃"},
            {"field": "equipment", "value": "家用哑铃", "stance": "owns", "evidence": "改用家用哑铃"},
            {"field": "general_preference", "value": "早上7点练", "stance": "prefers", "evidence": "早上7点练", "replaces": p1_short},
        ],
        use_rule_profile_fallback=False,
        now=t0 + timedelta(seconds=10),
    )
    await svc.commit_turn(bundle=b1, request_id="u1", message="double", response={"response": "ok", "status": "success", "request_id": "u1"})

    # 2. 跨会话并发：窗口 2 (更晚 t0+20s) 先把目标改成减脂、哑铃改成 rejects；
    #    迟到的旧请求 (t0+15s) 再提交 → 必须被时间戳保护跳过、不触发 UniqueViolationError、且不留孤儿 fact_events
    h_late = await svc.prepare_turn(uid, conv2, now=t0 + timedelta(seconds=15))
    b_late = await svc.process_and_route(
        hot=h_late,
        message="我想力量，用哑铃",
        intent_value="training",
        intent_group="training",
        roles=["training"],
        raw_llm_candidates=[
            {"field": "primary_goal", "value": "力量", "stance": "wants", "evidence": "我想力量"},
            {"field": "equipment", "value": "哑铃", "stance": "owns", "evidence": "用哑铃"},
        ],
        use_rule_profile_fallback=False,
        now=t0 + timedelta(seconds=15),
    )
    # 先提交更晚的窗口 1 请求 (t0+20s)
    h_newer = await svc.prepare_turn(uid, conv1, now=t0 + timedelta(seconds=20))
    b_newer = await svc.process_and_route(
        hot=h_newer,
        message="改减脂，不用哑铃了",
        intent_value="training",
        intent_group="training",
        roles=["training"],
        raw_llm_candidates=[
            {"field": "primary_goal", "value": "减脂", "stance": "wants", "evidence": "改减脂"},
            {"field": "equipment", "value": "哑铃", "stance": "rejects", "evidence": "不用哑铃了"},
        ],
        use_rule_profile_fallback=False,
        now=t0 + timedelta(seconds=20),
    )
    await svc.commit_turn(bundle=b_newer, request_id="u_new", message="new", response={"response": "ok", "status": "success", "request_id": "u_new"})

    # 再提交迟到的窗口 2 请求 (t0+15s)
    await svc.commit_turn(bundle=b_late, request_id="u_late", message="late", response={"response": "ok", "status": "success", "request_id": "u_late"})

    facts = await store.get_active_facts(uid, "self")
    by_key = {(f.field, f.canonical_key): f for f in facts}
    assert by_key[("primary_goal", "primary_goal")].value == "减脂"
    assert by_key[("equipment", "哑铃")].stance == "rejects"

    # 验证无孤儿 fact_events（每个 fact_event.fact_id 都真实存在于 memory_facts）
    pool = await store._ensure_pool()
    async with pool.acquire() as conn:
        orphans = await conn.fetchval(
            """
            SELECT COUNT(*) FROM fact_events e
            LEFT JOIN memory_facts f ON f.fact_id = e.fact_id
            WHERE e.user_id = $1 AND f.fact_id IS NULL
            """,
            uid,
        )
    assert int(orphans) == 0

    # 3. 验证同会话版本 CAS 冲突
    h_stale_ver = await svc.prepare_turn(uid, conv1)
    h_stale_ver.conversation.version = 0  # 故意传入过时版本
    b_cas = await svc.process_and_route(
        hot=h_stale_ver, message="你好", intent_value="greeting", intent_group="greeting", roles=["general"],
    )
    with pytest.raises(ConcurrencyConflictError):
        await svc.commit_turn(bundle=b_cas, request_id="u_cas", message="你好", response={"response": "hi", "status": "success", "request_id": "u_cas"})


@pytest.mark.asyncio
async def test_pg_memory_epoch_fence_and_scoped_forget(pg_env):
    svc, store, cache, alloc_user, alloc_conv = pg_env
    uid = alloc_user("forget")
    conv = alloc_conv(uid, "f")

    h1 = await svc.prepare_turn(uid, conv)
    b1 = await svc.process_and_route(
        hot=h1,
        message="我有哑铃，也有弹力带，上个月刚做完ACL手术，体重75kg",
        intent_value="training",
        intent_group="training",
        roles=["training"],
        raw_llm_candidates=[
            {"field": "equipment", "value": "哑铃", "stance": "owns", "evidence": "我有哑铃"},
            {"field": "equipment", "value": "弹力带", "stance": "owns", "evidence": "也有弹力带"},
            {"field": "safety_flag", "value": "ACL手术", "stance": "reported", "evidence": "上个月刚做完ACL手术"},
        ],
        use_rule_profile_fallback=False,
    )
    await svc.commit_turn(bundle=b1, request_id="f1", message="init", response={"response": "ok", "status": "success", "request_id": "f1"})

    # 准备一个在途前台请求（快照旧 epoch=1）
    h_inflight = await svc.prepare_turn(uid, conv)
    b_inflight = await svc.process_and_route(
        hot=h_inflight,
        message="我想力量",
        intent_value="training",
        intent_group="training",
        roles=["training"],
        raw_llm_candidates=[{"field": "primary_goal", "value": "力量", "stance": "wants", "evidence": "我想力量"}],
        use_rule_profile_fallback=False,
    )

    # 1. 局部删除单条事实“哑铃” → 弹力带与 ACL 手术保留，且写入 delete 审计事件
    mem = await svc.list_memory(uid)
    db_id = next(f["fact_id"] for f in mem["facts"] if f["canonical_key"] == "哑铃")
    r_single = await svc.forget(uid, fact_id=db_id)
    assert r_single["memory_epoch"] == 2 and r_single["deleted"]["facts"] == 1
    after_single = await svc.list_memory(uid)
    keys_after_single = {f["canonical_key"] for f in after_single["facts"]}
    assert "哑铃" not in keys_after_single and "弹力带" in keys_after_single

    # 2. 在途旧 epoch=1 前台提交被写栅栏拦住，绝不复活/写脏
    _, fenced = await svc.commit_turn(
        bundle=b_inflight, request_id="f_late", message="我想力量",
        response={"response": "ok", "status": "success", "request_id": "f_late"},
    )
    assert fenced is True
    assert not any(f["field"] == "primary_goal" for f in (await svc.list_memory(uid))["facts"])

    # 3. scope=profile 删除档案但保留 safety_flag；scope=health 单独删除 safety_flag
    await svc.forget(uid, scope="profile")
    after_prof = await svc.list_memory(uid)
    assert any(f["field"] == "safety_flag" for f in after_prof["facts"])
    assert not any(f["field"] == "equipment" for f in after_prof["facts"])

    await svc.forget(uid, scope="health")
    assert not (await svc.list_memory(uid))["facts"]

    # 4. scope=all 彻底清理 conversations / request_receipts / outbox
    await svc.forget(uid, scope="all")
    assert await svc.get_turn_receipt(uid, conv, "f1") is None
    conv_meta, _ = await store.get_conversation_meta(uid, conv)
    assert conv_meta.version == 0


@pytest.mark.asyncio
async def test_pg_outbox_reclaim_cursor_cas_55_turns_order_and_pgvector_recall(pg_env):
    svc, store, cache, alloc_user, alloc_conv = pg_env
    uid = alloc_user("vec")
    conv_self = alloc_conv(uid, "self")
    conv_proxy = alloc_conv(uid, "proxy")
    conv_many = alloc_conv(uid, "many")

    # 1. 验证 get_turns_after 在超过 50 轮时返回“最新的 50 轮（6..55）且升序排列”
    pool = await store._ensure_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO conversations (conv_id, user_id, version) VALUES ($1, $2, 55)",
            conv_many, uid,
        )
        for seq in range(1, 56):
            await conn.execute(
                """
                INSERT INTO conversation_turns (turn_id, conv_id, user_id, turn_seq, subject_id, subjects_involved, user_msg, assistant_msg, request_id)
                VALUES ($1, $2, $3, $4, 'self', ARRAY['self']::text[], $5, 'ok', $6)
                """,
                f"trn_{conv_many}_{seq}", conv_many, uid, seq, f"msg-{seq}", f"r-{seq}",
            )
    latest_50 = await store.get_turns_after(uid, conv_many, 0, limit=50)
    assert len(latest_50) == 50
    assert latest_50[0].turn_seq == 6 and latest_50[-1].turn_seq == 55

    # 2. 写入纯代问对话 + 本人对话，并将两者置为空闲 45 分钟
    hp = await svc.prepare_turn(uid, conv_proxy)
    bp = await svc.process_and_route(
        hot=hp, message="帮我爸安排训练", intent_value="training", intent_group="training", roles=["training"],
    )
    await svc.commit_turn(bundle=bp, request_id="vp1", message="帮我爸安排训练", response={"response": "好", "status": "success", "request_id": "vp1"})

    hs = await svc.prepare_turn(uid, conv_self)
    bs = await svc.process_and_route(
        hot=hs, message="我练腿深蹲时膝盖不舒服，5公里25分钟配速是多少？",
        intent_value="training", intent_group="training", roles=["training"],
    )
    await svc.commit_turn(
        bundle=bs, request_id="vs1", message="我练腿深蹲时膝盖不舒服，5公里25分钟配速是多少？",
        response={"response": "5分/公里", "status": "success", "request_id": "vs1"},
    )
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE conversations SET last_active_at = NOW() - INTERVAL '45 minutes' WHERE conv_id = ANY($1::text[])",
            [conv_proxy, conv_self],
        )

    # 扫描空闲会话：仅本人对话入队，纯代问对话不入队
    enqueued = await store.enqueue_idle_episode_jobs(idle_minutes=30)
    assert enqueued >= 1
    async with pool.acquire() as conn:
        proxy_jobs = await conn.fetchval("SELECT COUNT(*) FROM memory_outbox WHERE conv_id = $1", conv_proxy)
        self_job_id = await conn.fetchval(
            "SELECT event_id FROM memory_outbox WHERE conv_id = $1 AND job_type = 'episode' LIMIT 1",
            conv_self,
        )
    assert int(proxy_jobs) == 0 and self_job_id is not None

    # 3. 模拟 Worker 1 领取后崩溃（租约过期）→ Worker 2 回收并写入真实 1024 维 pgvector
    #    仅领取我们刚创建的任务（避免受库里其他无关记录干扰）
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE memory_outbox SET status = 'running', claim_version = 1, attempts = 1, lease_until = NOW() - INTERVAL '10 seconds' WHERE event_id = $1",
            self_job_id,
        )
        # 验证旧 claim_version 续租失败、匹配 claim_version 续租成功（先把 lease_until 拉回过去供 worker 回收）
    assert await store.renew_outbox_lease(self_job_id, claim_version=999, lease_seconds=60) is False

    worker = MemoryOutboxWorker(store, cache, svc.consolidator)
    processed = await worker.drain(max_jobs=10)
    assert processed >= 1

    # 4. 真实 pgvector 1024 维余弦检索 + 原文 SQL 回查
    q_vec = await svc.embedder.embed("上次聊练腿深蹲和5公里配速")
    assert q_vec is not None and len(q_vec) == 1024
    eps = await store.search_episodes(uid, q_vec, exclude_conv_id="other_conv", topic="training", top_k=3, min_score=0.35)
    assert len(eps) == 1 and eps[0].conv_id == conv_self
    raw_turns = await store.get_turns_in_range(uid, conv_self, 1, 1)
    assert len(raw_turns) == 1 and "5公里25分钟" in raw_turns[0].user_msg

    # 零向量 NaN 安全校验（绝不抛异常也不误命中）
    zero_hits = await store.search_episodes(uid, [0.0] * 1024, min_score=0.35)
    assert zero_hits == []

    # 5. 软删情景卡片后，再次扫描空闲会话绝不再入队（防死循环烧钱）
    await svc.forget(uid, scope="episodes")
    await store.enqueue_idle_episode_jobs(idle_minutes=30)
    async with pool.acquire() as conn:
        requeued = await conn.fetchval(
            "SELECT COUNT(*) FROM memory_outbox WHERE conv_id = $1 AND status IN ('pending', 'running')",
            conv_self,
        )
    assert int(requeued) == 0

    # 6. 验证真实 PG 摘要游标 CAS（新游标成功，重复旧游标被拒）
    _, settings_now = await store.get_conversation_meta(uid, conv_many)
    sum_job_1 = f"job_sum1_{uuid.uuid4().hex[:8]}"
    sum_job_2 = f"job_sum2_{uuid.uuid4().hex[:8]}"
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO memory_outbox (event_id, user_id, conv_id, job_type, source_range, dedupe_key, status, claim_version, epoch)
            VALUES ($1, $3, $4, 'summarize', '1-10', $5, 'running', 1, $7),
                   ($2, $3, $4, 'summarize', '1-8', $6, 'running', 1, $7)
            """,
            sum_job_1, sum_job_2, uid, conv_many, f"sum:{conv_many}:1-10", f"sum:{conv_many}:1-8", settings_now.memory_epoch,
        )
    s1 = ConversationSummary.from_content(conv_many, uid, 10, {"topics": ["training"], "answered_questions": [], "decisions": [], "open_questions": []}, 1)
    s2 = ConversationSummary.from_content(conv_many, uid, 8, {"topics": ["training"], "answered_questions": [], "decisions": [], "open_questions": []}, 1)
    assert await store.complete_summary_job(event_id=sum_job_1, claim_version=1, expected_epoch=settings_now.memory_epoch, expected_upto=0, summary=s1) is True
    # 游标已推进至 10，拿旧 expected_upto=0 写回必须被 CAS 拒绝
    assert await store.complete_summary_job(event_id=sum_job_2, claim_version=1, expected_epoch=settings_now.memory_epoch, expected_upto=0, summary=s2) is False
    conv_after_sum, _ = await store.get_conversation_meta(uid, conv_many)
    assert conv_after_sum.summarized_upto == 10 and conv_after_sum.summary_version == 1


@pytest.mark.asyncio
async def test_pg_true_concurrent_writes_task_states_settings_and_background_epoch_fence(pg_env):
    import asyncio

    svc, store, cache, alloc_user, alloc_conv = pg_env
    uid = alloc_user("conc")
    conv_a = alloc_conv(uid, "ca")
    conv_b = alloc_conv(uid, "cb")
    t0 = utcnow()

    # 1. 真并发（asyncio.gather）跨会话同时写同一单值字段与同一集合字段：零 UniqueViolationError、零死锁
    ha = await svc.prepare_turn(uid, conv_a, now=t0)
    hb = await svc.prepare_turn(uid, conv_b, now=t0 + timedelta(seconds=2))
    ba = await svc.process_and_route(
        hot=ha,
        message="想增肌，我有哑铃，体重74kg",
        intent_value="training",
        intent_group="training",
        roles=["training"],
        raw_llm_candidates=[
            {"field": "primary_goal", "value": "增肌", "stance": "wants", "evidence": "想增肌"},
            {"field": "equipment", "value": "哑铃", "stance": "owns", "evidence": "我有哑铃"},
        ],
        use_rule_profile_fallback=False,
        now=t0,
    )
    bb = await svc.process_and_route(
        hot=hb,
        message="改减脂，不用哑铃了，体重73kg",
        intent_value="training",
        intent_group="training",
        roles=["training"],
        raw_llm_candidates=[
            {"field": "primary_goal", "value": "减脂", "stance": "wants", "evidence": "改减脂"},
            {"field": "equipment", "value": "哑铃", "stance": "rejects", "evidence": "不用哑铃了"},
        ],
        use_rule_profile_fallback=False,
        now=t0 + timedelta(seconds=2),
    )
    res_a, res_b = await asyncio.gather(
        svc.commit_turn(bundle=ba, request_id="ca1", message="a", response={"response": "ok", "status": "success", "request_id": "ca1"}),
        svc.commit_turn(bundle=bb, request_id="cb1", message="b", response={"response": "ok", "status": "success", "request_id": "cb1"}),
    )
    assert res_a[0] == 1 and res_b[0] == 1
    facts = await store.get_active_facts(uid, "self")
    by_key = {(f.field, f.canonical_key): f for f in facts}
    assert by_key[("primary_goal", "primary_goal")].value == "减脂"
    assert by_key[("equipment", "哑铃")].stance == "rejects"
    metrics = await store.get_latest_metrics(uid, "self", ["weight_kg"])
    assert metrics["weight_kg"].value == 73.0

    # 2. task_states 完整 PG 持久化与收口（COLLECTING → READY → COMPLETED）
    ht1 = await svc.prepare_turn(uid, conv_a)
    bt1 = await svc.process_and_route(
        hot=ht1,
        message="帮我算体脂，身高180cm，体重73kg",
        intent_value="fitness_general",
        intent_group="fitness_general",
        roles=["general"],
        requested_tool="estimate_body_fat",
    )
    assert bt1.active_task is not None and bt1.active_task.status.value == "COLLECTING"
    await svc.commit_turn(bundle=bt1, request_id="t_c1", message="算体脂", response={"response": "请补充年龄和性别", "status": "success", "request_id": "t_c1"})

    active_in_pg = await store.get_active_tasks(uid, conv_a, subject_id="self")
    assert len(active_in_pg) == 1 and active_in_pg[0].tool_name == "estimate_body_fat"

    ht2 = await svc.prepare_turn(uid, conv_a)
    bt2 = await svc.process_and_route(
        hot=ht2,
        message="30，男",
        intent_value="fitness_general",
        intent_group="fitness_general",
        roles=["general"],
    )
    assert bt2.active_task is not None and bt2.active_task.status.value == "READY"
    await svc.commit_turn(
        bundle=bt2,
        request_id="t_c2",
        message="30，男",
        response={"response": "体脂约18%", "status": "success", "request_id": "t_c2"},
        tool_traces=[{"tool_name": "estimate_body_fat", "success": True, "result_success": True}],
    )
    assert await store.get_active_tasks(uid, conv_a, subject_id="self") == []

    # 3. update_settings 生效 + 缓存自动识别偏好变化
    upd = await svc.update_settings(uid, {"metric_auto_reuse": True, "health": False})
    assert upd["settings"]["metric_auto_reuse"] is True and upd["settings"]["health"] is False
    ht3 = await svc.prepare_turn(uid, conv_a)
    assert ht3.cache_hit is False  # 设置变动触发缓存失配并回源重建
    assert ht3.settings.metric_auto_reuse is True and ht3.settings.health is False

    # 4. 后台 Outbox 任务被 memory_epoch 写栅栏拦截 + fail_outbox_job 退避 + mark_outbox_done + backlog 计数
    pool = await store._ensure_pool()
    old_epoch = ht3.snapshot_epoch
    ep_job = f"job_ep_fence_{uuid.uuid4().hex[:8]}"
    fail_job = f"job_fail_{uuid.uuid4().hex[:8]}"
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO memory_outbox (event_id, user_id, conv_id, job_type, source_range, dedupe_key, status, claim_version, attempts, epoch)
            VALUES ($1, $3, $4, 'episode', '1-2', $5, 'running', 1, 1, $7),
                   ($2, $3, $4, 'summarize', '1-2', $6, 'running', 1, 1, $7)
            """,
            ep_job, fail_job, uid, conv_a, f"epf:{conv_a}", f"fail:{conv_a}", old_epoch,
        )
    assert await store.outbox_backlog_count() >= 2
    await store.fail_outbox_job(fail_job, claim_version=1, error="temporary_llm_error")
    await store.mark_outbox_done(fail_job, claim_version=1, note="manual_done")

    # 用户执行遗忘（epoch + 1），旧 epoch 的后台 Episode 写回必须被 PG 写栅栏拒绝
    await svc.forget(uid, scope="episodes")
    from memory.models import EpisodicMemory
    stale_ep = EpisodicMemory(
        episode_id=f"ep_stale_{uuid.uuid4().hex[:8]}",
        user_id=uid, conv_id=conv_a, subject_scope="self", source_turn_range="1-2",
        topic="training", summary="不应复活的旧记忆", embedding=[0.1] * 1024, embedding_model="BAAI/bge-m3",
    )
    assert await store.complete_episode_job(event_id=ep_job, claim_version=1, expected_epoch=old_epoch, episode=stale_ep) is False
    mem_final = await svc.list_memory(uid)
    assert mem_final["episodes"] == []

    # 5. 高并发压测：先确保用户设置行已存在，再让 8 个不同会话同时向全新事实写入同一单值与同一集合
    uid_storm = alloc_user("storm")
    await svc.update_settings(uid_storm, {"profile": True})
    t_base = utcnow()
    storm_bundles = []
    for i in range(8):
        cid = alloc_conv(uid_storm, f"st_{i}")
        ti = t_base + timedelta(seconds=i)
        hi = await svc.prepare_turn(uid_storm, cid, now=ti)
        goal_val = "减脂" if i == 7 else ("增肌" if i % 2 == 0 else "力量")
        stance_val = "rejects" if i == 7 else "owns"
        bi = await svc.process_and_route(
            hot=hi,
            message=f"目标{goal_val}，哑铃",
            intent_value="training",
            intent_group="training",
            roles=["training"],
            raw_llm_candidates=[
                {"field": "primary_goal", "value": goal_val, "stance": "wants", "evidence": f"目标{goal_val}"},
                {"field": "equipment", "value": "哑铃", "stance": stance_val, "evidence": "哑铃"},
            ],
            use_rule_profile_fallback=False,
            now=ti,
        )
        storm_bundles.append((i, bi))
    # 故意乱序并发提交（最晚的 t_base+7s 混在中间）
    ordered = [storm_bundles[7], storm_bundles[2], storm_bundles[0], storm_bundles[5],
               storm_bundles[1], storm_bundles[6], storm_bundles[3], storm_bundles[4]]
    await asyncio.gather(*(
        svc.commit_turn(
            bundle=b, request_id=f"storm_{i}", message="storm",
            response={"response": "ok", "status": "success", "request_id": f"storm_{i}"},
        )
        for i, b in ordered
    ))
    storm_facts = {(f.field, f.canonical_key): f for f in await store.get_active_facts(uid_storm, "self")}
    assert storm_facts[("primary_goal", "primary_goal")].value == "减脂"
    assert storm_facts[("equipment", "哑铃")].stance == "rejects"

