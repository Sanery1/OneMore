"""Step 1 统一可观测性 Trace 底座与可视化大屏测试套件。"""
from __future__ import annotations

import asyncio
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from evaluation.dashboard import export_dashboard_html, export_from_jsonl, render_dashboard_html
from monitor.tracing import (
    RequestTrace,
    TraceStore,
    attach_span_tree,
    build_span_tree,
    extract_retrieval_docs,
    hydrate_doc,
    start_span,
    trace_context,
)


def _usage(in_tok: int, out_tok: int):
    return SimpleNamespace(input_tokens=in_tok, output_tokens=out_tok)


def _text_resp(text: str, in_tok: int = 100, out_tok: int = 40, stop_reason: str = "end_turn"):
    return SimpleNamespace(
        content=[{"type": "text", "text": text}],
        stop_reason=stop_reason,
        usage=_usage(in_tok, out_tok),
    )


def _tool_use_resp(tool_id: str, name: str, tool_input: dict, in_tok: int = 120, out_tok: int = 50):
    return SimpleNamespace(
        content=[{"type": "tool_use", "id": tool_id, "name": name, "input": tool_input}],
        stop_reason="tool_use",
        usage=_usage(in_tok, out_tok),
    )


def _ancestor_names(span_map: dict, span_id: str) -> list[str]:
    names = []
    cur = span_map.get(span_id)
    visited = set()
    while cur and cur["span_id"] not in visited:
        visited.add(cur["span_id"])
        names.append(cur["name"])
        pid = cur.get("parent_id")
        cur = span_map.get(pid) if pid else None
    return names


# ── 1. 嵌套 Span、模型字段与 Token 汇总 ────────────────────────────────────────

def test_nested_spans_tree_model_and_token_aggregation(tmp_path):
    store = TraceStore(path=tmp_path / "traces.jsonl")
    trace = RequestTrace(
        request_id="req-nested-1",
        user_id="user-alpha",
        conv_id="conv-1",
        query="深蹲主要练什么？",
        metadata={"source": "online"},
    )

    with trace_context(trace):
        with start_span("intent_recognition", kind="intent", message=trace.query) as s_intent:
            s_intent.set_tokens(110, 35, model="claude-sonnet")
            s_intent.set_attribute("llm_called", True)

        with start_span("routing_decision", kind="routing", primary_agent="training"):
            pass

        with start_span("agent:training", kind="agent_turn", model="claude-sonnet", agent_type="training"):
            with start_span("llm_call:training#1", kind="llm_call", model="claude-sonnet") as s_llm1:
                s_llm1.set_tokens(300, 60, model="claude-sonnet")
                s_llm1.set_attribute("llm_called", True)
            with start_span("tool:search_knowledge_base", kind="tool_call", tool_name="search_knowledge_base") as s_tool:
                with start_span("retrieval:knowledge_search", kind="retrieval"):
                    with start_span("query_rewrite", kind="query_rewrite", model="claude-sonnet") as s_rw:
                        s_rw.set_tokens(90, 25, model="claude-sonnet")
                        s_rw.set_attribute("llm_called", True)
                    with start_span("vector_recall", kind="vector_recall"):
                        pass
                    with start_span("rerank", kind="rerank", model="claude-sonnet") as s_rr:
                        s_rr.set_tokens(210, 20, model="claude-sonnet")
                        s_rr.set_attribute("llm_called", True)
                s_tool.update_attributes({"success": True, "result_success": True})
            with start_span("llm_call:training#2", kind="llm_call", model="claude-sonnet") as s_llm2:
                s_llm2.set_tokens(520, 180, model="claude-sonnet")
                s_llm2.set_attribute("llm_called", True)

    trace.response = "深蹲主要锻炼股四头肌、臀大肌与核心稳定肌群。"
    trace.finalize()
    saved = store.append(trace)

    # Token 精确汇总，不重复计数
    assert saved["total_input_tokens"] == 110 + 300 + 90 + 210 + 520
    assert saved["total_output_tokens"] == 35 + 60 + 25 + 20 + 180
    assert saved["total_tokens"] == saved["total_input_tokens"] + saved["total_output_tokens"]
    assert saved["llm_call_count"] == 5
    assert saved["tool_call_count"] == 1
    assert saved["tool_success_count"] == 1
    assert saved["retrieval_count"] == 1
    assert saved["metadata"]["source"] == "online"

    # start_span(..., model=...) 正确写入顶层 span.model，而非漏在 attributes 中
    agent_span = next(s for s in saved["spans"] if s["name"] == "agent:training")
    assert agent_span["model"] == "claude-sonnet"
    assert "model" not in agent_span["attributes"]

    # 即使是 0ms 瞬时节点，父节点也严格排在子节点之前
    idx_by_name = {s["name"]: i for i, s in enumerate(saved["spans"])}
    assert idx_by_name["agent:training"] < idx_by_name["llm_call:training#1"]
    assert idx_by_name["retrieval:knowledge_search"] < idx_by_name["query_rewrite"]

    tree = build_span_tree(saved["spans"])
    assert [n["name"] for n in tree] == ["intent_recognition", "routing_decision", "agent:training"]
    agent_node = tree[2]
    assert [c["name"] for c in agent_node["children"]] == [
        "llm_call:training#1",
        "tool:search_knowledge_base",
        "llm_call:training#2",
    ]
    retrieval_node = agent_node["children"][1]["children"][0]
    assert retrieval_node["name"] == "retrieval:knowledge_search"
    assert [c["name"] for c in retrieval_node["children"]] == ["query_rewrite", "vector_recall", "rerank"]


# ── 2. 业务数据完整落盘 + 凭据密钥底线防护 ─────────────────────────────────────

def test_business_data_preserved_while_secrets_redacted(tmp_path):
    jsonl_path = tmp_path / "traces.jsonl"
    store = TraceStore(path=jsonl_path)

    raw_query = "我身高180cm体重78kg，算BMI；顺便误粘了 sk-secretkey1234567890 和 Bearer abcdefgh123456"
    raw_doc_body = "完整知识文档正文：" + ("深蹲下蹲时保持脊柱中立与膝盖沿脚尖方向移动。" * 20)
    raw_tool_input = {
        "tool_name": "calculate_bmi",
        "height_cm": 180,
        "weight_kg": 78,
        "api_key": "sk-secretkey1234567890",
        "password": "my-secret-password",
    }
    raw_tool_output = {
        "success": True,
        "calculation_result": {"value": 24.07, "unit": "kg/m^2"},
        "docs": [raw_doc_body],
    }
    raw_response = "根据您的身高180cm、体重78kg，BMI 为 24.07 kg/m^2。"

    trace = RequestTrace(request_id="req-raw-1", user_id="u-raw", conv_id="c-raw", query=raw_query)
    with trace_context(trace):
        with start_span("tool:calculate_bmi", kind="tool_call", tool_name="calculate_bmi", input=raw_tool_input) as sp:
            sp.update_attributes({"output": raw_tool_output, "success": True, "result_success": True})
    trace.response = raw_response
    trace.finalize()
    store.append(trace)

    raw_text = jsonl_path.read_text(encoding="utf-8")
    # 业务数据（身高体重、计算结果、文档全文、最终回复）100% 原样保留
    assert "身高180cm体重78kg" in raw_text
    assert "24.07" in raw_text
    assert raw_doc_body in raw_text
    assert raw_response in raw_text

    # 意外混入的密钥/令牌被安全底线遮蔽
    assert "sk-secretkey1234567890" not in raw_text
    assert "abcdefgh123456" not in raw_text
    assert "my-secret-password" not in raw_text

    loaded = TraceStore.load_from_jsonl(jsonl_path)
    assert len(loaded) == 1
    rec = loaded[0]
    assert rec["spans"][0]["attributes"]["input"]["height_cm"] == 180
    assert rec["spans"][0]["attributes"]["input"]["weight_kg"] == 78
    assert rec["spans"][0]["attributes"]["input"]["api_key"] == "[REDACTED]"
    assert rec["spans"][0]["attributes"]["input"]["password"] == "[REDACTED]"
    assert rec["spans"][0]["attributes"]["output"] == raw_tool_output


# ── 3. 文档池去重瘦身与全文无损还原 ────────────────────────────────────────────

def test_document_pool_deduplicates_and_hydrates_full_text(tmp_path):
    long_doc_a = {"document_id": "d-1", "title": "长文档A", "topic": "training", "score": 0.91, "content": "A正文：" + ("渐进超负荷原则" * 150)}
    long_doc_b = {"document_id": "d-2", "title": "长文档B", "topic": "training", "score": 0.85, "content": "B正文：" + ("抗阻训练恢复周期" * 150)}

    trace = RequestTrace(request_id="req-dedup-1", query="渐进超负荷")
    with trace_context(trace):
        with start_span("retrieval:knowledge_search", kind="retrieval") as ret:
            with start_span("vector_recall", kind="vector_recall") as vr1:
                vr1.set_attribute("results", trace.intern_docs([long_doc_a, long_doc_b]))
            with start_span("vector_recall", kind="vector_recall") as vr2:
                vr2.set_attribute("results", trace.intern_docs([long_doc_b, long_doc_a]))
            with start_span("rerank", kind="rerank") as rr:
                rr.update_attributes({
                    "before_docs": trace.intern_docs([long_doc_a, long_doc_b]),
                    "after_docs": trace.intern_docs([long_doc_b]),
                })
            ret.update_attributes({
                "candidates_before_rerank": trace.intern_docs([long_doc_a, long_doc_b]),
                "final_results": trace.intern_docs([long_doc_b]),
            })
    trace.finalize()
    rec = trace.to_dict()

    # 两篇文档全文在整条 Trace 中只各存 1 份
    assert len(rec["documents"]) == 2
    serialized = json.dumps(rec, ensure_ascii=False)
    assert serialized.count("渐进超负荷原则" * 150) == 1
    assert serialized.count("抗阻训练恢复周期" * 150) == 1

    # 评测与展示可通过 helper 无损还原各阶段全文
    raw_docs = extract_retrieval_docs(rec, stage="raw_vector")
    before_docs = extract_retrieval_docs(rec, stage="before_rerank")
    final_docs = extract_retrieval_docs(rec, stage="final")
    assert len(raw_docs) == 2 and raw_docs[0]["content"] == long_doc_a["content"]
    assert len(before_docs) == 2 and before_docs[1]["content"] == long_doc_b["content"]
    assert len(final_docs) == 1 and final_docs[0]["content"] == long_doc_b["content"]


# ── 4. 跨线程 asyncio.to_thread 继承 + 并发追加与 JSONL 写盘安全 ──────────────

@pytest.mark.asyncio
async def test_to_thread_context_inheritance_and_concurrent_jsonl_safety(tmp_path):
    jsonl_path = tmp_path / "concurrent_traces.jsonl"
    store = TraceStore(path=jsonl_path, max_memory=100)

    # 4a) 验证真实的 asyncio.to_thread 自动继承外层 RequestTrace 与 parent span_id
    tr_thread = RequestTrace(request_id="req-to-thread", query="cross-thread test")

    def blocking_work(tag: str):
        with start_span(f"thread_child:{tag}", kind="internal", tag=tag) as sp:
            sp.set_attribute("done", True)

    with trace_context(tr_thread):
        with start_span("parent_a", kind="agent_turn"):
            await asyncio.gather(
                asyncio.to_thread(blocking_work, "a1"),
                asyncio.to_thread(blocking_work, "a2"),
            )
        with start_span("parent_b", kind="agent_turn"):
            await asyncio.to_thread(blocking_work, "b1")

    tr_thread.finalize()
    span_map = {s["span_id"]: s for s in tr_thread.to_dict()["spans"]}
    for sp in span_map.values():
        if sp["name"].startswith("thread_child:a"):
            assert "parent_a" in _ancestor_names(span_map, sp["span_id"])
            assert "parent_b" not in _ancestor_names(span_map, sp["span_id"])
        elif sp["name"] == "thread_child:b1":
            assert "parent_b" in _ancestor_names(span_map, sp["span_id"])
            assert "parent_a" not in _ancestor_names(span_map, sp["span_id"])

    # 4b) 40 线程并发刷写 JSONL，绝不交错损坏
    def write_trace(idx: int):
        tr = RequestTrace(
            request_id=f"req-disk-{idx}",
            user_id=f"user-{idx}",
            query=f"并发写入测试问题 #{idx} " + ("长文本内容" * 30),
        )
        with trace_context(tr):
            with start_span(f"step-{idx}", kind="llm_call", model="test-model") as sp:
                sp.set_tokens(100 + idx, 50 + idx, model="test-model")
                sp.set_attribute("payload", {"idx": idx, "blob": "X" * 500})
        tr.response = f"并发响应 #{idx}"
        tr.finalize()
        store.append(tr)

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(write_trace, range(40)))

    lines = [line for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 40
    parsed = [json.loads(line) for line in lines]
    assert {item["request_id"] for item in parsed} == {f"req-disk-{i}" for i in range(40)}


# ── 5. 文件尾倒序读取 & 异步读写 ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_tail_read_and_async_trace_store(tmp_path):
    jsonl_path = tmp_path / "tail_traces.jsonl"
    store = TraceStore(path=jsonl_path, max_memory=10)

    for i in range(60):
        tr = RequestTrace(request_id=f"req-tail-{i:03d}", query=f"问题 #{i} " + ("细节说明" * 40))
        tr.response = f"回复 #{i}"
        tr.finalize()
        await store.append_async(tr)

    # 清空内存缓存，强制走文件尾倒序磁盘读取
    store.clear_memory()

    recent_5 = await store.recent_async(limit=5)
    assert [r["request_id"] for r in recent_5] == [f"req-tail-{i:03d}" for i in range(59, 54, -1)]

    tail_loaded = TraceStore.load_from_jsonl(jsonl_path, limit=4)
    assert [r["request_id"] for r in tail_loaded] == ["req-tail-056", "req-tail-057", "req-tail-058", "req-tail-059"]

    hit = await store.get_async("req-tail-012")
    assert hit is not None and hit["request_id"] == "req-tail-012"
    assert await store.get_async("req-nonexistent") is None


# ── 6. 意图缓存命中不伪造耗时/Token + 解析失败保留真实 Token ───────────────────

@pytest.mark.asyncio
async def test_intent_cache_hit_and_parse_failure_token_accounting():
    from core.intent_recognizer import IntentRecognizer

    rec = IntentRecognizer.__new__(IntentRecognizer)
    rec.model = "intent-model"
    rec.threshold = 0.5
    rec._embedding_enabled = False
    rec._embedding = SimpleNamespace(enabled=False)
    rec._cache = {}
    rec._cache_expiries = {}
    rec.cache_hits = 0
    rec.cache_misses = 0

    async def mock_create(**kwargs):
        await asyncio.sleep(0.03)
        return _text_resp(
            json.dumps({"intent": "training", "confidence": 0.92, "reasoning": "训练问题"}, ensure_ascii=False),
            in_tok=150,
            out_tok=42,
        )

    rec.client = SimpleNamespace(messages=SimpleNamespace(create=mock_create))

    # 第 1 次：未命中缓存，真实调用 LLM
    tr1 = RequestTrace(request_id="req-cache-1", query="深蹲怎么练")
    with trace_context(tr1):
        res1 = await rec.recognize("深蹲怎么练")
    tr1.finalize()
    d1 = tr1.to_dict()
    assert res1.intent.value == "training"
    assert d1["llm_call_count"] == 1
    assert d1["total_input_tokens"] == 150
    assert d1["total_output_tokens"] == 42
    assert d1["spans"][0]["attributes"]["cache_hit"] is False
    assert d1["spans"][0]["duration_ms"] >= 20.0

    # 第 2 次：命中缓存，必须 0 次 LLM 调用、0 Token、真实极短耗时（绝不抄第 1 次）
    tr2 = RequestTrace(request_id="req-cache-2", query="深蹲怎么练")
    with trace_context(tr2):
        res2 = await rec.recognize("深蹲怎么练")
    tr2.finalize()
    d2 = tr2.to_dict()
    assert res2.intent.value == "training"
    assert d2["llm_call_count"] == 0
    assert d2["total_input_tokens"] == 0
    assert d2["total_output_tokens"] == 0
    assert d2["spans"][0]["attributes"]["cache_hit"] is True
    assert d2["spans"][0]["attributes"]["llm_called"] is False
    assert d2["spans"][0]["duration_ms"] < 15.0

    # 第 3 次：LLM 返回非 JSON 导致解析异常，仍保留真实已消耗 Token
    rec.client = SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock(return_value=_text_resp("这不是合法JSON", in_tok=188, out_tok=33)))
    )
    tr3 = RequestTrace(request_id="req-parse-err", query="解析失败问题")
    with trace_context(tr3):
        await rec.recognize("解析失败问题")
    tr3.finalize()
    d3 = tr3.to_dict()
    assert d3["total_input_tokens"] == 188
    assert d3["total_output_tokens"] == 33
    assert d3["spans"][0]["attributes"]["llm_failed"] is True


# ── 7. 异常与超时路径仍完整落盘 + 裸编排器不污染硬盘 ──────────────────────────

@pytest.mark.asyncio
async def test_timeout_and_exception_persist_partial_trace_and_default_store_is_memory(tmp_path):
    from agents.agent_orchestrator import AgentOrchestrator, AgentType, GeneralAgent, Request, ResponseComposer
    from core.intent_recognizer import IntentCategory, UrgencyLevel

    store = TraceStore(path=tmp_path / "err_traces.jsonl")

    async def slow_llm(**kwargs):
        await asyncio.sleep(5)
        return _text_resp("never reached")

    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch._pool = {AgentType.GENERAL: [GeneralAgent(SimpleNamespace(messages=SimpleNamespace(create=slow_llm)), "m")]}
    orch._composer = ResponseComposer(SimpleNamespace(messages=SimpleNamespace(create=slow_llm)), "m")
    orch._recent_tool_traces = deque(maxlen=50)
    orch._trace_store = store
    orch._trace_source = "online"

    req_timeout = Request(
        message="你好",
        user_id="u-timeout",
        conv_id="c-timeout",
        intent=IntentCategory.GREETING,
        intent_group="greeting",
        urgency=UrgencyLevel.LOW,
    )
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.08):
            await orch.run(req_timeout)

    saved_timeout = store.get(req_timeout.request_id)
    assert saved_timeout is not None
    assert saved_timeout["status"] in {"cancelled", "timeout"}
    assert len(saved_timeout["spans"]) >= 2  # routing + agent_turn + llm_call 均保留现场

    # 验证未传 trace_store 的裸编排器只走内存，不落盘
    bare = AgentOrchestrator.__new__(AgentOrchestrator)
    assert bare._get_trace_store().persist is False


# ── 8. 多用户高并发隔离 + asyncio.gather 双 Agent 并行 + Composer 异常标红 ─────

@pytest.mark.asyncio
async def test_multi_user_concurrency_and_parallel_dual_agent_parent_isolation(tmp_path):
    from agents.agent_orchestrator import (
        AgentOrchestrator,
        AgentType,
        GeneralAgent,
        NutritionAgent,
        Request,
        ResponseComposer,
        TrainingAgent,
        build_shared_rag_tools,
    )
    from core.intent_recognizer import BusinessAnalysis, IntentCategory, IntentResult, UrgencyLevel
    from tooling.tool_manager import MCPToolManager, Tool

    store = TraceStore(path=tmp_path / "parallel_traces.jsonl", max_memory=200)

    def make_manager():
        mgr = MCPToolManager.__new__(MCPToolManager)
        mgr._model = "rerank-model"
        mgr._tools = {}
        mgr._cache = {}
        mgr._cache_versions = {}

        async def mock_mgr_create(**kwargs):
            prompt = kwargs["messages"][0]["content"]
            await asyncio.sleep(0.015)
            if "改写为" in prompt:
                if "训练" in prompt or "深蹲" in prompt:
                    return _text_resp('["深蹲肌肉群与技术要点", "squat biomechanics"]', 80, 22)
                return _text_resp('["训练后蛋白质摄入窗口", "post workout nutrition"]', 85, 24)
            return _text_resp("[1, 0]", 160, 14)

        mgr._client = SimpleNamespace(messages=SimpleNamespace(create=mock_mgr_create))

        async def kb_handler(params, context):
            await asyncio.sleep(0.01)
            topic = params.get("topic", "general")
            q = params.get("query", "")
            if topic == "training":
                return [
                    {"document_id": "doc-tr-1", "title": "深蹲基础", "topic": "training", "score": 0.78, "content": f"训练候选A({q})：" + "股四头肌与臀大肌协同发力。" * 15},
                    {"document_id": "doc-tr-2", "title": "深蹲进阶要点", "topic": "training", "score": 0.91, "content": f"训练候选B({q})：" + "核心绷紧与髋膝同步伸展。" * 15},
                ]
            return [
                {"document_id": "doc-nu-1", "title": "日常饮水", "topic": "nutrition", "score": 0.72, "content": f"营养候选A({q})：" + "训练前后分次补水。" * 15},
                {"document_id": "doc-nu-2", "title": "训练后营养原则", "topic": "nutrition", "score": 0.93, "content": f"营养候选B({q})：" + "适量优质蛋白质与碳水化合物协同促进恢复。" * 15},
            ]

        mgr.register(Tool("knowledge_search", "kb", kb_handler, {"type": "object"}, cache_ttl=0.0, supports_rerank=True))
        return mgr

    tool_manager = make_manager()

    async def mock_agent_llm(**kwargs):
        system = kwargs.get("system", "")
        msgs = kwargs.get("messages", [])
        await asyncio.sleep(0.012)
        has_tool_result = any(
            isinstance(m.get("content"), list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in m["content"])
            for m in msgs
        )
        if not system:
            return _text_resp("综合回复：训练方面注重深蹲动作规范，营养方面注重练后蛋白与碳水补充。", 340, 95)
        if "训练指导角色" in system:
            if not has_tool_result:
                return _tool_use_resp("tu-train", "search_knowledge_base", {"query": "深蹲怎么练", "top_k": 2, "topic": "training"}, 210, 45)
            return _text_resp("训练回复：深蹲需保持脊柱中立，核心绷紧。", 420, 88)
        if "运动营养角色" in system:
            if not has_tool_result:
                return _tool_use_resp("tu-nutr", "search_knowledge_base", {"query": "训练后吃什么", "top_k": 2, "topic": "nutrition"}, 215, 46)
            return _text_resp("营养回复：训练后建议补充适量蛋白质和碳水。", 430, 92)
        return _text_resp("通用回复", 150, 40)

    fake_client = SimpleNamespace(messages=SimpleNamespace(create=mock_agent_llm))
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch._pool = {
        AgentType.GENERAL: [GeneralAgent(fake_client, "claude-sonnet")],
        AgentType.TRAINING: [TrainingAgent(fake_client, "claude-sonnet")],
        AgentType.NUTRITION: [NutritionAgent(fake_client, "claude-sonnet")],
    }
    orch._composer = ResponseComposer(fake_client, "claude-sonnet")
    orch._recent_tool_traces = deque(maxlen=200)
    orch._trace_store = store
    orch._trace_source = "online"
    orch.set_shared_tools(build_shared_rag_tools(tool_manager))

    async def mock_recognize(message, history=None):
        with start_span("intent_recognition", kind="intent", message=message) as sp:
            sp.set_tokens(150, 40, model="claude-sonnet")
            sp.set_attribute("llm_called", True)
            analysis = BusinessAnalysis.from_dict(
                {
                    "questions": [
                        {"text": "深蹲怎么练", "topic": "training", "needs_clarification": False, "health_assessment": False},
                        {"text": "训练后吃什么", "topic": "nutrition", "needs_clarification": False, "health_assessment": False},
                    ],
                    "entities": {"exercise_name": ["深蹲"]},
                },
                message,
            )
            return IntentResult(
                intent=IntentCategory.TRAINING,
                confidence=0.94,
                urgency=UrgencyLevel.LOW,
                intent_group="training",
                entities={"exercise_name": ["深蹲"]},
                reasoning="包含训练与营养双诉求",
                latency_ms=12.0,
                source_scores={"llm": 0.96, "embedding": 0.88, "pattern": 0.9},
                analysis=analysis,
            )

    orch._intent_recognizer = SimpleNamespace(recognize=mock_recognize)

    async def run_one_user(user_idx: int):
        msg = f"[U{user_idx}] 深蹲怎么练；同时训练后吃什么"
        req = Request(message=msg, user_id=f"user-{user_idx}", conv_id=f"conv-{user_idx}")
        return await orch.run(req)

    results = await asyncio.gather(*(run_one_user(i) for i in range(12)))
    assert len(results) == 12

    for idx, res in enumerate(results):
        tr = res.trace
        assert tr is not None
        assert tr["user_id"] == f"user-{idx}"
        assert tr["query"] == f"[U{idx}] 深蹲怎么练；同时训练后吃什么"
        assert tr["primary_agent"] == "training"
        assert tr["supporting_agents"] == ["nutrition"]
        assert tr["retrieval_count"] == 2
        assert tr["tool_call_count"] == 2
        assert tr["tool_success_count"] == 2
        assert tr["total_tokens"] > 0
        assert len(tr["documents"]) > 0

        span_map = {s["span_id"]: s for s in tr["spans"]}
        train_ret = [s for s in tr["spans"] if s["kind"] == "retrieval" and s["attributes"].get("topic") == "training"]
        nutr_ret = [s for s in tr["spans"] if s["kind"] == "retrieval" and s["attributes"].get("topic") == "nutrition"]
        assert len(train_ret) == 1 and len(nutr_ret) == 1

        train_anc = _ancestor_names(span_map, train_ret[0]["span_id"])
        nutr_anc = _ancestor_names(span_map, nutr_ret[0]["span_id"])
        assert "agent:training" in train_anc and "agent:nutrition" not in train_anc
        assert "agent:nutrition" in nutr_anc and "agent:training" not in nutr_anc
        assert "parallel_agents" in train_anc and "parallel_agents" in nutr_anc

        for sp in tr["spans"]:
            if sp["kind"] in {"query_rewrite", "vector_recall", "rerank"}:
                anc = _ancestor_names(span_map, sp["span_id"])
                assert ("agent:training" in anc) ^ ("agent:nutrition" in anc)

        comp_spans = [s for s in tr["spans"] if s["kind"] == "composer"]
        assert len(comp_spans) == 1
        assert comp_spans[0]["input_tokens"] == 340
        assert comp_spans[0]["output_tokens"] == 95
        assert comp_spans[0]["model"] == "claude-sonnet"

    disk_rows = TraceStore.load_from_jsonl(tmp_path / "parallel_traces.jsonl")
    assert len(disk_rows) == 12
    assert {r["user_id"] for r in disk_rows} == {f"user-{i}" for i in range(12)}


@pytest.mark.asyncio
async def test_composer_fallback_marks_span_error():
    from agents.agent_orchestrator import AgentResponse, AgentType, Request, ResponseComposer

    failing_client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=RuntimeError("composer down"))))
    composer = ResponseComposer(failing_client, "comp-model")
    req = Request(message="深蹲怎么练，练完吃什么", user_id="u", conv_id="c")
    responses = [
        AgentResponse(AgentType.TRAINING, "深蹲注意脊柱中立。", True),
        AgentResponse(AgentType.NUTRITION, "练后补充蛋白质。", True),
    ]

    tr = RequestTrace(request_id="req-comp-err", query=req.message)
    with trace_context(tr):
        res = await composer.compose_result(req, responses)
    tr.finalize()

    assert "深蹲注意脊柱中立" in res.content and "补充说明" in res.content
    comp_span = tr.to_dict()["spans"][0]
    assert comp_span["status"] == "error"
    assert comp_span["attributes"]["fallback"] is True
    assert "composer down" in (comp_span["error"] or "")


# ── 9. 重排截断修复（默认 800 字结构化预览）与文档池全文保留 ─────────────────────

@pytest.mark.asyncio
async def test_rerank_fixes_200_char_truncation_while_tracing_full_docs():
    from tooling.tool_manager import MCPToolManager

    mgr = MCPToolManager.__new__(MCPToolManager)
    mgr._model = "rerank-model"
    captured_prompts = []

    async def capture_create(**kwargs):
        captured_prompts.append(kwargs["messages"][0]["content"])
        return _text_resp("[1, 0]", 130, 12)

    mgr._client = SimpleNamespace(messages=SimpleNamespace(create=capture_create))

    mid_marker = "VISIBLE_WITHIN_800_CHARS"
    tail_marker = "FULL_TEXT_BEYOND_800_CHARS"
    long_items = [
        {"title": "Doc0", "content": ("A" * 260) + mid_marker + ("X" * 600) + tail_marker + "_0"},
        {"title": "Doc1", "content": ("B" * 260) + mid_marker + ("Y" * 600) + tail_marker + "_1"},
        {"title": "Doc2", "content": ("C" * 260) + mid_marker + ("Z" * 600) + tail_marker + "_2"},
    ]

    trace = RequestTrace(request_id="req-rerank-800", query="测试重排截断修复")
    with trace_context(trace):
        result_items, reranked = await mgr._rerank_with_status("测试查询", long_items, top_k=2)

    assert reranked is True
    assert [d["title"] for d in result_items] == ["Doc1", "Doc0"]
    # Step 4 修复 [:200] 截断后，200 字之后的关键词已对 LLM 重排可见（上限 800 字）
    assert len(captured_prompts) == 1
    assert mid_marker in captured_prompts[0]
    assert tail_marker not in captured_prompts[0]

    # Trace 中通过 documents 文档池完整保存全文（包含 >800 字尾部），且可无损还原
    rec = trace.to_dict()
    rr_span = rec["spans"][0]
    assert rr_span["kind"] == "rerank"
    assert rr_span["model"] == "rerank-model"
    assert rr_span["input_tokens"] == 130
    assert rr_span["output_tokens"] == 12
    assert "doc_ref" in rr_span["attributes"]["before_docs"][0]
    assert tail_marker + "_0" in hydrate_doc(rr_span["attributes"]["before_docs"][0], rec["documents"])["content"]
    assert tail_marker + "_1" in hydrate_doc(rr_span["attributes"]["after_docs"][0], rec["documents"])["content"]


# ── 10. 静态模板 HTML 渲染、防注入、无 span_tree 死冗余与 FastAPI 分账 ──────────

def test_dashboard_template_render_offline_export_and_no_span_tree_bloat(tmp_path):
    jsonl_path = tmp_path / "dash.jsonl"
    store = TraceStore(path=jsonl_path)

    tr = RequestTrace(
        request_id="req-html-1",
        user_id="u-html",
        conv_id="c-html",
        query="测试 </script><script>alert(1)</script> 和 __SCRIPTS__ 占位符安全",
    )
    with trace_context(tr):
        with start_span("retrieval:knowledge_search", kind="retrieval", query=tr.query, sub_queries=[tr.query, "改写查询"]) as sp:
            docs = tr.intern_docs([{"title": "标题1", "content": "候选全文1"}])
            sp.update_attributes({
                "candidates_before_rerank": docs,
                "final_results": docs,
                "reranked": True,
                "candidate_count": 1,
                "result_count": 1,
            })
    tr.response = "完整原始回复"
    tr.finalize()
    store.append(tr)

    # 即使传入带 span_tree 的字典，渲染结果也会剥离死冗余
    html = render_dashboard_html([attach_span_tree(tr.to_dict())], mode="offline")
    assert "<!DOCTYPE html>" in html
    assert "INITIAL_TRACES" in html
    assert '"span_tree"' not in html
    assert "</script><script>alert(1)</script>" not in html
    assert "<\\/script>" in html
    assert "__SCRIPTS__" in html  # 用户文本中的占位符原样保留，未被二次替换

    out_html = tmp_path / "exported.html"
    exported = export_from_jsonl(jsonl_path, out_html)
    assert exported.exists()
    content = exported.read_text(encoding="utf-8")
    assert "req-html-1" in content
    assert "候选全文1" in content

    out_direct = tmp_path / "direct.html"
    export_dashboard_html([tr], out_direct)
    assert out_direct.exists()


@pytest.mark.asyncio
async def test_api_trace_full_dashboard_and_online_eval_isolation(tmp_path, monkeypatch):
    import httpx
    import api.main as api

    monkeypatch.setenv("ECHOMIND_ENV", "development")
    monkeypatch.delenv("ECHOMIND_API_TOKENS", raising=False)

    # 服务未初始化时返回 503
    monkeypatch.setattr(api, "_orchestrator", None)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        assert (await http.get("/trace/full")).status_code == 503
        assert (await http.get("/dashboard")).status_code == 503

    online_store = TraceStore(path=tmp_path / "online_traces.jsonl")
    eval_store = TraceStore(path=tmp_path / "eval_traces.jsonl")

    tr_online = RequestTrace(request_id="req-online-1", user_id="u-1", conv_id="c-1", query="肌酸是什么？", metadata={"source": "online"})
    with trace_context(tr_online):
        with start_span("intent_recognition", kind="intent", intent="supplement") as sp:
            sp.set_tokens(95, 28, model="claude-sonnet")
            sp.set_attribute("llm_called", True)
    tr_online.response = "肌酸是人体内天然存在的含氮有机酸。"
    tr_online.finalize()
    online_store.append(tr_online)

    tr_eval = RequestTrace(request_id="req-eval-1", user_id="eval_user", conv_id="eval_0", query="深蹲要点", metadata={"source": "eval"})
    tr_eval.response = "保持脊柱中立。"
    tr_eval.finalize()
    eval_store.append(tr_eval)

    def make_stub(store):
        return SimpleNamespace(
            get_full_trace_async=store.get_async,
            get_recent_full_traces_async=store.recent_async,
        )

    monkeypatch.setattr(api, "_orchestrator", make_stub(online_store))
    monkeypatch.setattr(api, "_eval_orchestrator", make_stub(eval_store))

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        # 默认仅看 online，不附带冗余 span_tree
        r_online = await http.get("/trace/full?limit=10")
        assert r_online.status_code == 200
        body = r_online.json()
        assert body["source"] == "online"
        assert body["count"] == 1
        assert body["items"][0]["request_id"] == "req-online-1"
        assert "span_tree" not in body["items"][0]

        # 按需 include_tree=true 才附带 span_tree
        r_one = await http.get("/trace/full?request_id=req-online-1&include_tree=true")
        assert r_one.status_code == 200
        one = r_one.json()
        assert one["found"] is True
        assert one["trace"]["total_tokens"] == 123
        assert len(one["trace"]["span_tree"]) == 1

        # source=eval 隔离查看评测记录
        r_eval = await http.get("/trace/full?source=eval")
        assert r_eval.status_code == 200
        assert [item["request_id"] for item in r_eval.json()["items"]] == ["req-eval-1"]

        # source=all 合并查看
        r_all = await http.get("/trace/full?source=all")
        assert r_all.status_code == 200
        assert {item["request_id"] for item in r_all.json()["items"]} == {"req-online-1", "req-eval-1"}

        # /dashboard 支持 source=eval
        r_dash = await http.get("/dashboard?source=eval")
        assert r_dash.status_code == 200
        assert "text/html" in r_dash.headers["content-type"]
        assert "req-eval-1" in r_dash.text
        assert "req-online-1" not in r_dash.text
        assert '"span_tree"' not in r_dash.text


@pytest.mark.asyncio
async def test_chat_http_intent_cache_hit_and_timeout_trace_persistence(tmp_path, monkeypatch):
    import sys
    import types
    import fakeredis.aioredis
    import httpx
    import api.main as api
    from agents.agent_orchestrator import (
        AgentOrchestrator,
        AgentType,
        BaseAgent,
        GeneralAgent,
        NutritionAgent,
        ResponseComposer,
        TrainingAgent,
    )
    from core.concurrency import KeyedLocks
    from core.intent_recognizer import IntentRecognizer
    try:
        import chromadb  # noqa: F401
    except ModuleNotFoundError:
        monkeypatch.setitem(sys.modules, "chromadb", types.ModuleType("chromadb"))
    from memory.conversation_memory import MemoryManager

    monkeypatch.setenv("ECHOMIND_ENV", "development")
    monkeypatch.delenv("ECHOMIND_API_TOKENS", raising=False)
    monkeypatch.setattr(BaseAgent, "_requires_retrieval", lambda self, req: False)

    memory = MemoryManager.__new__(MemoryManager)
    memory._redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    memory._request_locks = KeyedLocks()
    memory._query_episodic = AsyncMock(return_value={})
    memory._get_profile = AsyncMock(return_value={})

    online_store = TraceStore(path=tmp_path / "chat_traces.jsonl")
    agent_client = SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock(return_value=_text_resp("深蹲主要练股四头肌与臀大肌。", 200, 50)))
    )

    rec = IntentRecognizer.__new__(IntentRecognizer)
    rec.model = "intent-model"
    rec.threshold = 0.5
    rec._embedding_enabled = False
    rec._embedding = SimpleNamespace(enabled=False)
    rec._cache = {}
    rec._cache_expiries = {}
    rec.cache_hits = 0
    rec.cache_misses = 0

    async def mock_intent_create(**kwargs):
        await asyncio.sleep(0.03)
        return _text_resp(
            json.dumps({"intent": "training", "confidence": 0.93, "reasoning": "训练问题"}, ensure_ascii=False),
            in_tok=160,
            out_tok=35,
        )

    rec.client = SimpleNamespace(messages=SimpleNamespace(create=mock_intent_create))

    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch._intent_recognizer = rec
    orch._pool = {
        AgentType.GENERAL: [GeneralAgent(agent_client, "chat-model")],
        AgentType.TRAINING: [TrainingAgent(agent_client, "chat-model")],
        AgentType.NUTRITION: [NutritionAgent(agent_client, "chat-model")],
    }
    orch._composer = ResponseComposer(agent_client, "chat-model")
    orch._recent_tool_traces = deque(maxlen=50)
    orch._trace_store = online_store
    orch._trace_source = "online"

    monkeypatch.setattr(api, "_memory", memory)
    monkeypatch.setattr(api, "_memory_v2", None)
    monkeypatch.setattr(api, "_orchestrator", orch)
    monkeypatch.setattr(api, "_profile_updater", None)
    monkeypatch.setattr(api, "_monitor", None)

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
            # 1) 第一次提问：意图未命中缓存（1 次 intent LLM + 1 次 agent LLM）
            r1 = await http.post("/chat", json={"message": "深蹲练什么？", "user_id": "u-chat", "conv_id": "c-1"})
            assert r1.status_code == 200
            t1 = online_store.get(r1.json()["request_id"])
            assert t1 is not None
            assert t1["metadata"]["source"] == "online"
            assert t1["llm_call_count"] == 2
            assert t1["total_input_tokens"] == 160 + 200
            intent_sp1 = next(s for s in t1["spans"] if s["kind"] == "intent")
            assert intent_sp1["attributes"]["cache_hit"] is False
            assert intent_sp1["ended_at"] != ""

            # 2) 不同会话问同样问题：意图命中缓存，只计 1 次 agent LLM，绝不伪造意图 Token 或延迟
            r2 = await http.post("/chat", json={"message": "深蹲练什么？", "user_id": "u-chat", "conv_id": "c-2"})
            assert r2.status_code == 200
            t2 = online_store.get(r2.json()["request_id"])
            assert t2 is not None
            assert t2["llm_call_count"] == 1
            assert t2["total_input_tokens"] == 200
            intent_sp2 = next(s for s in t2["spans"] if s["kind"] == "intent")
            assert intent_sp2["attributes"]["cache_hit"] is True
            assert intent_sp2["attributes"]["llm_called"] is False
            assert intent_sp2["input_tokens"] == 0
            assert intent_sp2["duration_ms"] < 15.0

            # 3) 超时请求返回 504，同时必须保留超时现场 Trace 到磁盘
            async def hang_llm(**kwargs):
                await asyncio.sleep(5)
                return _text_resp("never")

            agent_client.messages.create = hang_llm
            original_timeout = asyncio.timeout
            monkeypatch.setattr(api.asyncio, "timeout", lambda _sec: original_timeout(0.1))
            r3 = await http.post("/chat", json={"message": "深蹲练什么？", "user_id": "u-chat", "conv_id": "c-3"})
            assert r3.status_code == 504

            disk_traces = TraceStore.load_from_jsonl(tmp_path / "chat_traces.jsonl")
            assert len(disk_traces) == 3
            timeout_trace = disk_traces[-1]
            assert timeout_trace["status"] == "timeout"
            assert timeout_trace["error_code"] == "TimeoutError"
            assert any(s["kind"] == "llm_call" for s in timeout_trace["spans"])
    finally:
        await memory._redis.aclose()


@pytest.mark.asyncio
async def test_chat_v2_records_full_nested_trace_and_renders_dashboard(tmp_path, monkeypatch):
    import fakeredis.aioredis
    import httpx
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
    from core.intent_recognizer import IntentRecognizer
    from memory.consolidation import MemoryConsolidator
    from memory.service import MemoryService
    from memory.stores.in_memory import InMemoryMemoryStore
    from memory.stores.redis_cache import RedisSessionCacheStore
    from tooling.tool_manager import MCPToolManager

    monkeypatch.setenv("ECHOMIND_ENV", "development")
    monkeypatch.delenv("ECHOMIND_API_TOKENS", raising=False)
    monkeypatch.setattr(BaseAgent, "_requires_retrieval", lambda self, req: False)

    store = InMemoryMemoryStore()
    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    cache = RedisSessionCacheStore(client=fake_redis)
    svc = MemoryService(store=store, cache=cache, consolidator=MemoryConsolidator(client=None, embedder=None))

    online_store = TraceStore(path=tmp_path / "v2_chat_traces.jsonl")
    agent_calls = 0

    async def mock_agent_create(**kwargs):
        nonlocal agent_calls
        agent_calls += 1
        if agent_calls == 1:
            return _tool_use_resp(
                "tool_bmi_1",
                "calculate_bmi",
                {"weight_kg": 70, "height_cm": 175, "task_id": "calc_1"},
                in_tok=220,
                out_tok=55,
            )
        if agent_calls == 2:
            return _text_resp("你的 BMI 约 22.86，处于正常范围。", in_tok=310, out_tok=65)
        return _text_resp("膝盖扭伤后深蹲应控制幅度并避免疼痛角度。", in_tok=240, out_tok=50)

    agent_client = SimpleNamespace(messages=SimpleNamespace(create=mock_agent_create))

    rec = IntentRecognizer.__new__(IntentRecognizer)
    rec.model = "intent-model"
    rec.threshold = 0.5
    rec._embedding_enabled = False
    rec._embedding = SimpleNamespace(enabled=False)
    rec._cache = {}
    rec._cache_expiries = {}
    rec.cache_hits = 0
    rec.cache_misses = 0

    async def mock_intent_create(**kwargs):
        prompt_text = kwargs["messages"][0]["content"]
        if '用户消息: "我身高175cm，体重70kg，帮我算一下BMI"' in prompt_text:
            payload = {
                "intent": "fitness_general",
                "confidence": 0.94,
                "reasoning": "BMI 计算请求",
                "analysis": {
                    "questions": [
                        {
                            "text": "帮我算一下BMI",
                            "topic": "general",
                            "needs_clarification": False,
                            "health_assessment": False,
                            "kind": "calculation",
                            "calculation_tool": "calculate_bmi",
                        }
                    ],
                    "entities": {
                        "goal": [],
                        "exercise_name": [],
                        "equipment": [],
                        "experience": [],
                        "food_name": [],
                        "supplement_name": [],
                    },
                    "subject_hint": "self",
                    "memory_candidates": [],
                },
            }
            return _text_resp(json.dumps(payload, ensure_ascii=False), in_tok=150, out_tok=45)
        payload = {
            "intent": "training",
            "confidence": 0.92,
            "reasoning": "训练伤情注意咨询",
            "analysis": {
                "questions": [
                    {
                        "text": "深蹲要注意什么？",
                        "topic": "training",
                        "needs_clarification": False,
                        "health_assessment": False,
                        "kind": "knowledge",
                        "calculation_tool": None,
                    }
                ],
                "entities": {
                    "goal": [],
                    "exercise_name": ["深蹲"],
                    "equipment": [],
                    "experience": [],
                    "food_name": [],
                    "supplement_name": [],
                },
                "subject_hint": "self",
                "memory_candidates": [
                    {
                        "field": "safety_flag",
                        "value": "膝盖扭伤",
                        "stance": "reported",
                        "evidence": "我膝盖之前扭伤过",
                    }
                ],
            },
        }
        return _text_resp(json.dumps(payload, ensure_ascii=False), in_tok=170, out_tok=48)

    rec.client = SimpleNamespace(messages=SimpleNamespace(create=mock_intent_create))

    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch._intent_recognizer = rec
    orch._pool = {
        AgentType.GENERAL: [GeneralAgent(agent_client, "chat-model")],
        AgentType.TRAINING: [TrainingAgent(agent_client, "chat-model")],
        AgentType.NUTRITION: [NutritionAgent(agent_client, "chat-model")],
        AgentType.ESCALATION: [EscalationAgent(agent_client, "chat-model")],
    }
    orch._composer = ResponseComposer(agent_client, "chat-model")
    orch._recent_tool_traces = deque(maxlen=50)
    orch._trace_store = online_store
    orch._trace_source = "online"
    manager = MCPToolManager(api_key="test")
    orch.set_shared_tools(build_fitness_tools(manager))

    monkeypatch.setattr(api, "_memory_v2", svc)
    monkeypatch.setattr(api, "_memory", None)
    monkeypatch.setattr(api, "_orchestrator", orch)
    monkeypatch.setattr(api, "_eval_orchestrator", None)
    monkeypatch.setattr(api, "_profile_updater", None)
    monkeypatch.setattr(api, "_monitor", None)

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
            # Turn 1: 走 _chat_v2 + 本地工具计算，验证完整嵌套 Trace 与 Dashboard 渲染
            r1 = await http.post(
                "/chat",
                json={
                    "message": "我身高175cm，体重70kg，帮我算一下BMI",
                    "user_id": "u-v2-trace",
                    "conv_id": "c-v2-1",
                    "client_request_id": "cid-v2-1",
                },
            )
            assert r1.status_code == 200
            body1 = r1.json()
            rid1 = body1["request_id"]
            assert rid1 and rid1 != "cid-v2-1"
            assert "calculate_bmi" in body1["tools_used"]

            r_full = await http.get(f"/trace/full?request_id={rid1}&include_tree=true")
            assert r_full.status_code == 200
            full_data = r_full.json()
            assert full_data["found"] is True
            trace1 = full_data["trace"]
            assert trace1["metadata"]["memory_version"] == "v2"
            assert trace1["metadata"]["source"] == "online"
            assert trace1["status"] == "success"
            assert trace1["span_tree"]

            span_names1 = [s["name"] for s in trace1["spans"]]
            assert "memory_v2:prepare" in span_names1
            assert "intent_recognition" in span_names1
            assert "memory_v2:route" in span_names1
            assert "routing_decision" in span_names1
            assert "memory_v2:commit" in span_names1
            assert any(s["kind"] == "agent_turn" for s in trace1["spans"])
            assert any(s["kind"] == "tool_call" and s["name"] == "tool:calculate_bmi" for s in trace1["spans"])

            prep_sp1 = next(s for s in trace1["spans"] if s["name"] == "memory_v2:prepare")
            route_sp1 = next(s for s in trace1["spans"] if s["name"] == "memory_v2:route")
            assert prep_sp1["attributes"]["recent_turns"] == 0
            assert route_sp1["attributes"]["degraded"] is False
            assert "safety_flag_count" in route_sp1["attributes"]
            assert "has_active_task" in route_sp1["attributes"]

            assert trace1["llm_call_count"] == 3
            assert trace1["total_input_tokens"] == 150 + 220 + 310
            assert trace1["total_output_tokens"] == 45 + 55 + 65

            # 工具与记忆诊断接口也按同一 request_id 可查
            r_tool = await http.get(f"/trace/tool/{rid1}")
            assert r_tool.status_code == 200
            assert r_tool.json()["found"] is True
            assert r_tool.json()["trace"]["memory"]["degraded"] is False

            # Dashboard 渲染包含该 request_id 与 memory_v2 阶段
            r_dash = await http.get(f"/dashboard?request_id={rid1}")
            assert r_dash.status_code == 200
            assert "text/html" in r_dash.headers["content-type"]
            assert rid1 in r_dash.text
            assert "memory_v2:prepare" in r_dash.text
            assert "memory_v2:commit" in r_dash.text

            # Turn 2: 验证多轮上下文递增及 safety_flag_count 记录
            r2 = await http.post(
                "/chat",
                json={
                    "message": "我膝盖之前扭伤过，深蹲要注意什么？",
                    "user_id": "u-v2-trace",
                    "conv_id": "c-v2-1",
                    "client_request_id": "cid-v2-2",
                },
            )
            assert r2.status_code == 200
            rid2 = r2.json()["request_id"]
            r_full2 = await http.get(f"/trace/full?request_id={rid2}")
            assert r_full2.status_code == 200 and r_full2.json()["found"] is True
            trace2 = r_full2.json()["trace"]
            prep_sp2 = next(s for s in trace2["spans"] if s["name"] == "memory_v2:prepare")
            route_sp2 = next(s for s in trace2["spans"] if s["name"] == "memory_v2:route")
            assert prep_sp2["attributes"]["recent_turns"] == 1
            assert route_sp2["attributes"]["safety_flag_count"] >= 1

            disk_traces = TraceStore.load_from_jsonl(tmp_path / "v2_chat_traces.jsonl")
            assert [t["request_id"] for t in disk_traces] == [rid1, rid2]
    finally:
        await svc.close()


@pytest.mark.asyncio
async def test_chat_v2_degraded_conservative_trace_matches_response_request_id(tmp_path, monkeypatch):
    import fakeredis.aioredis
    import httpx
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
    from core.intent_recognizer import IntentRecognizer
    from memory.consolidation import MemoryConsolidator
    from memory.service import MemoryService
    from memory.stores.in_memory import InMemoryMemoryStore
    from memory.stores.redis_cache import RedisSessionCacheStore

    monkeypatch.setenv("ECHOMIND_ENV", "development")
    monkeypatch.delenv("ECHOMIND_API_TOKENS", raising=False)
    monkeypatch.setattr(BaseAgent, "_requires_retrieval", lambda self, req: False)

    store = InMemoryMemoryStore()
    monkeypatch.setattr(store, "get_conversation_meta", AsyncMock(side_effect=RuntimeError("pg unavailable")))
    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    cache = RedisSessionCacheStore(client=fake_redis)
    svc = MemoryService(store=store, cache=cache, consolidator=MemoryConsolidator(client=None, embedder=None))

    online_store = TraceStore(path=tmp_path / "v2_degraded_traces.jsonl")
    agent_client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=_text_resp("unused"))))

    rec = IntentRecognizer.__new__(IntentRecognizer)
    rec.model = "intent-model"
    rec.threshold = 0.5
    rec._embedding_enabled = False
    rec._embedding = SimpleNamespace(enabled=False)
    rec._cache = {}
    rec._cache_expiries = {}
    rec.cache_hits = 0
    rec.cache_misses = 0
    rec.client = SimpleNamespace(
        messages=SimpleNamespace(
            create=AsyncMock(
                return_value=_text_resp(
                    json.dumps({"intent": "training", "confidence": 0.91, "reasoning": "个人负重评估"}, ensure_ascii=False),
                    in_tok=140,
                    out_tok=30,
                )
            )
        )
    )

    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch._intent_recognizer = rec
    orch._pool = {
        AgentType.GENERAL: [GeneralAgent(agent_client, "chat-model")],
        AgentType.TRAINING: [TrainingAgent(agent_client, "chat-model")],
        AgentType.NUTRITION: [NutritionAgent(agent_client, "chat-model")],
        AgentType.ESCALATION: [EscalationAgent(agent_client, "chat-model")],
    }
    orch._composer = ResponseComposer(agent_client, "chat-model")
    orch._recent_tool_traces = deque(maxlen=50)
    orch._trace_store = online_store
    orch._trace_source = "online"

    monkeypatch.setattr(api, "_memory_v2", svc)
    monkeypatch.setattr(api, "_memory", None)
    monkeypatch.setattr(api, "_orchestrator", orch)
    monkeypatch.setattr(api, "_eval_orchestrator", None)
    monkeypatch.setattr(api, "_profile_updater", None)
    monkeypatch.setattr(api, "_monitor", None)

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
            r = await http.post(
                "/chat",
                json={
                    "message": "我现在深蹲能加到100kg吗？",
                    "user_id": "u-v2-deg",
                    "conv_id": "c-v2-deg",
                    "client_request_id": "cid-deg-1",
                },
            )
            assert r.status_code == 200
            assert r.headers.get("x-memory-degraded") == "true"
            body = r.json()
            rid = body["request_id"]
            assert rid and rid != "cid-deg-1"
            assert body["status"] == "partial"
            assert body["error_code"] == "memory_degraded"
            assert body["escalated"] is True
            assert body["agent_type"] == "escalation"

            # 用响应返回的 request_id 必须直接命中 /trace/full
            r_full = await http.get(f"/trace/full?request_id={rid}&include_tree=true")
            assert r_full.status_code == 200
            full_data = r_full.json()
            assert full_data["found"] is True
            trace = full_data["trace"]
            assert trace["request_id"] == rid
            assert trace["metadata"]["memory_version"] == "v2"
            assert trace["status"] == "partial"
            assert trace["error_code"] == "memory_degraded"
            assert trace["escalated"] is True
            assert trace["routing_reason"] == "memory_degraded_conservative"
            span_names = [s["name"] for s in trace["spans"]]
            assert "memory_v2:prepare" in span_names
            assert "intent_recognition" in span_names
            assert "memory_v2:route" in span_names
            assert "memory_v2:commit" in span_names
            route_sp = next(s for s in trace["spans"] if s["name"] == "memory_v2:route")
            assert route_sp["attributes"]["degraded"] is True

            # 工具/记忆诊断接口与 Dashboard 均按该 request_id 可查
            r_tool = await http.get(f"/trace/tool/{rid}")
            assert r_tool.status_code == 200
            assert r_tool.json()["found"] is True
            assert r_tool.json()["trace"]["memory"]["degraded"] is True

            r_dash = await http.get(f"/dashboard?request_id={rid}")
            assert r_dash.status_code == 200
            assert rid in r_dash.text
            assert "memory_degraded" in r_dash.text
    finally:
        await svc.close()
