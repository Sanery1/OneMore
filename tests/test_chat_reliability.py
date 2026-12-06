"""HTTP 链路回归（Memory V2）：使用内存主库 + FakeRedis 验证锁、事务、幂等与脱敏轨迹。"""
import asyncio
import json
import sys
import types
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fakeredis.aioredis
import httpx
import pytest
import pytest_asyncio

try:
    import chromadb
except ModuleNotFoundError:
    sys.modules["chromadb"] = types.ModuleType("chromadb")

import api.main as api
from agents.agent_orchestrator import (
    AgentOrchestrator, AgentType, NutritionAgent, GeneralAgent, TrainingAgent,
    ResponseComposer,
)
from agents.tools import AgentToolSpec
from core.intent_recognizer import IntentCategory, IntentRecognizer, IntentResult, UrgencyLevel
from memory.consolidation import MemoryConsolidator
from memory.service import MemoryService
from memory.stores.in_memory import InMemoryMemoryStore
from memory.stores.redis_cache import RedisSessionCacheStore


def text_response(text="回复完成", stop="end_turn"):
    return SimpleNamespace(content=[{"type": "text", "text": text}], stop_reason=stop)


@pytest_asyncio.fixture
async def services(monkeypatch):
    from agents.agent_orchestrator import BaseAgent
    monkeypatch.setattr(BaseAgent, "_requires_retrieval", lambda self, req: False)
    monkeypatch.setenv("ECHOMIND_ENV", "development")
    monkeypatch.delenv("ECHOMIND_API_TOKENS", raising=False)
    store = InMemoryMemoryStore()
    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    cache = RedisSessionCacheStore(client=fake_redis)
    memory = MemoryService(
        store=store,
        cache=cache,
        consolidator=MemoryConsolidator(client=None, embedder=None),
    )

    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=text_response())))
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch._pool = {
        kind: [cls(client, "test-model")]
        for kind, cls in [(AgentType.GENERAL, GeneralAgent), (AgentType.NUTRITION, NutritionAgent),
                          (AgentType.TRAINING, TrainingAgent)]
    }
    orch._composer = ResponseComposer(client, "test-model")
    orch._recent_tool_traces = deque(maxlen=200)
    recognizer = IntentRecognizer.__new__(IntentRecognizer)

    async def recognize(message, history=None, known_keys_hint="", enable_memory_extraction=False):
        return IntentResult(IntentCategory.NUTRITION, .95, UrgencyLevel.LOW, "nutrition",
                            recognizer._extract_entities(message), "test", 0)

    orch.recognize_intent = AsyncMock(side_effect=recognize)
    monkeypatch.setattr(api, "_memory_v2", memory)
    monkeypatch.setattr(api, "_orchestrator", orch)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        yield memory, orch, client, http
    await memory.close()


def body(message="蛋白粉摄入建议", request_id="one", conv_id="c"):
    return {"message": message, "user_id": "u", "conv_id": conv_id, "client_request_id": request_id}


@pytest.mark.asyncio
async def test_chat_carries_retrieved_parent_from_the_tool_trace(services, monkeypatch):
    from agents.agent_orchestrator import BaseAgent
    from agents.tools import build_shared_rag_tools
    from monitor.tracing import TraceStore
    from tooling.tool_manager import ToolResult

    _, orch, model, http = services
    monkeypatch.setattr(BaseAgent, "_requires_retrieval", lambda self, req: True)
    orch._trace_store = TraceStore()
    excerpt = "训练后的膳食可以提供肌肉恢复所需的营养"
    doc = {"title": "运动营养教材", "heading_path": "营养 > 蛋白质", "parent_id": "parent-17",
           "content": excerpt, "score": .8}
    manager = SimpleNamespace(search_with_rewrite=AsyncMock(
        return_value=ToolResult(True, [doc], "knowledge_search")
    ))
    orch._pool[AgentType.NUTRITION][0].set_shared_tools(build_shared_rag_tools(manager))
    failed_quote = "训练前可以逐步增加活动范围"
    model.messages.create.return_value = text_response(
        f"教材说明了恢复所需营养。「{excerpt}」[1]「{failed_quote}」[999] 这是附加的完整说明。"
        f"\n，并且「{excerpt}」[1]"
    )
    result = (await http.post("/chat", json=body())).json()
    trace = orch.get_full_trace(result["request_id"])
    logged_docs = next(span["attributes"]["output"]["results"] for span in trace["spans"]
                       if span["name"] == "tool:search_knowledge_base")
    assert result["retrieved_sources"][0]["parent_id"] == logged_docs[0]["parent_id"] == "parent-17"
    assert result["retrieved_sources"][0]["excerpt"] == doc["content"]
    assert result["sources"][0] == {**result["retrieved_sources"][0], "index": 1}
    assert not result["abstained"]
    assert result["citation_stats"] == {"cited": 1, "out_of_range": 1}
    assert "[1]" in result["response"] and "[999]" not in result["response"]
    validation = next(span for span in trace["spans"] if span["name"] == "citation_validation")
    assert validation["attributes"]["citation_out_of_range"] == 1
    assert validation["attributes"]["verbatim_passed"] == 1
    assert validation["attributes"]["verbatim_total"] == 2
    assert validation["attributes"]["dropped_fragments"] == 1
    assert validation["attributes"]["dropped_fragment_samples"] == [f"，并且「{excerpt}」[1]"]
    assert validation["attributes"]["verbatim_failed_samples"] == [f"[999] {failed_quote}"]
    assert validation["attributes"]["context_utilization"] == 1.0
    assert "「" not in result["response"] and excerpt not in result["response"]
    assert result["response"] == "教材说明了恢复所需营养。[1]\n这是附加的完整说明。"
    assert result["sourced_statements"] == ["教材说明了恢复所需营养。[1]"]
    assert result["synthesis_statements"] == ["这是附加的完整说明。"]
    assert result["verifiable_coverage"] == validation["attributes"]["verifiable_coverage"] == 0.5
    assert validation["attributes"]["sourced_sentences"] == validation["attributes"]["synthesis_sentences"] == 1
    assert (await http.post("/chat", json=body())).json() == result
    model.messages.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_chat_replays_receipt_written_before_citation_layers(services):
    memory, _, model, http = services
    request = body()
    await memory.store.save_receipt_only("u", "c", "one", request["message"], {
        "conv_id": "c", "response": "旧回复", "intent": "nutrition", "agent_type": "nutrition",
        "escalated": False, "latency_ms": 0.0,
    })

    response = await http.post("/chat", json=request)
    assert response.status_code == 200
    result = response.json()
    assert result["response"] == "旧回复"
    assert result["sourced_statements"] == result["synthesis_statements"] == []
    assert result["verifiable_coverage"] == 0.0
    model.messages.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_chat_uses_final_composer_layers(services, monkeypatch):
    from agents.agent_orchestrator import AgentResponse, RoutingDecision
    from core.citations import RetrievedSource

    _, orch, model, http = services
    excerpt = "训练后的膳食可以提供肌肉恢复所需的营养"
    source = RetrievedSource("运动营养教材", "营养", "parent-17", 0.8, excerpt)
    primary = AgentResponse(
        AgentType.NUTRITION, "营养 Agent 旧句。[1]", True, retrieved_sources=[source],
        sourced_statements=["营养 Agent 旧句。[1]"],
    )
    secondary = AgentResponse(
        AgentType.TRAINING, "训练 Agent 旧句。", True, synthesis_statements=["训练 Agent 旧句。"],
    )
    monkeypatch.setattr(orch, "_route_decision", lambda _: RoutingDecision(AgentType.NUTRITION, [AgentType.TRAINING]))
    monkeypatch.setattr(orch, "_execute", AsyncMock(side_effect=[primary, secondary]))
    model.messages.create.return_value = text_response(f"合成后的第一句。合成后的第二句。「{excerpt}」[1]")

    response = await http.post("/chat", json=body())
    assert response.status_code == 200
    result = response.json()
    assert result["response"] == "合成后的第一句。\n合成后的第二句。[1]"
    assert result["sourced_statements"] == ["合成后的第二句。[1]"]
    assert result["synthesis_statements"] == ["合成后的第一句。"]
    assert result["verifiable_coverage"] == 0.5


def test_uncited_sentence_is_kept_in_synthesis_layer():
    from core.citations import check_citations

    checked = check_citations("第一句话有教材依据。[1] 第二句没有出处。[15]", 1, require_evidence=True)
    assert checked.cited == checked.out_of_range == 1
    assert not checked.unsupported and checked.omitted == 1
    assert checked.synthesis == ("第二句没有出处。",)
    assert checked.text == "第一句话有教材依据。[1]\n第二句没有出处。"
    assert "[15]" not in checked.text
    limited = check_citations("教材没有提到该动作。相邻动作可用其他练法[1]。", 1, require_evidence=True)
    assert not limited.unsupported
    assert limited.sourced == ("相邻动作可用其他练法[1]。",)
    assert limited.synthesis == ("教材没有提到该动作。",)


@pytest.mark.asyncio
async def test_chat_returns_distinct_abstention_without_generating(services, monkeypatch):
    from agents.agent_orchestrator import BaseAgent
    from agents.tools import build_shared_rag_tools
    from tooling.tool_manager import ToolResult

    _, orch, model, http = services
    monkeypatch.setattr(BaseAgent, "_requires_retrieval", lambda self, req: True)
    manager = SimpleNamespace(search_with_rewrite=AsyncMock(
        return_value=ToolResult(False, [], "knowledge_search", error="检索未找到相关资料")
    ))
    orch._pool[AgentType.NUTRITION][0].set_shared_tools(build_shared_rag_tools(manager))
    response = await http.post("/chat", json=body())
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "abstained" and result["abstained"]
    assert result["sources"] == [] and result["citation_stats"] == {"cited": 0, "out_of_range": 0}
    assert "教材未覆盖这方面内容" in result["response"]
    assert result["sourced_statements"] == result["synthesis_statements"] == []
    assert result["verifiable_coverage"] == 0.0
    model.messages.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_turn_can_retry_after_recovery_without_duplicate_history(services):
    memory, orch, model, http = services
    model.messages.create.side_effect = RuntimeError("provider down")
    first = await http.post("/chat", json=body())
    assert first.status_code == 503
    assert first.json()["status"] == "failed" and first.json()["retryable"]
    assert len(await memory.store.get_turns_after("u", "c", 0)) == 0
    assert (await http.post("/chat", json=body("另一条消息"))).status_code == 409
    model.messages.create.side_effect = None
    recovered = await http.post("/chat", json=body())
    repeat = await http.post("/chat", json=body())
    assert recovered.status_code == repeat.status_code == 200
    assert recovered.json() == repeat.json()
    assert recovered.json()["status"] == "success"
    assert model.messages.create.await_count == 3  # 两次失败尝试 + 一次成功
    assert len(await memory.store.get_turns_after("u", "c", 0)) == 1
    assert await memory.get_trace(recovered.json()["request_id"])


@pytest.mark.asyncio
@pytest.mark.parametrize("text,stop,status,http_status", [
    ("", "end_turn", "failed", 503),
    ("蛋白粉需要先", "max_tokens", "partial", 200),
])
async def test_empty_and_truncated_answers_are_not_recorded_as_complete(services, text, stop, status, http_status):
    memory, orch, model, http = services
    model.messages.create.return_value = text_response(text, stop)
    response = await http.post("/chat", json=body())
    assert response.status_code == http_status and response.json()["status"] == status
    assert orch._pool[AgentType.NUTRITION][0].stats.success == 0
    if status == "partial":
        repeat = await http.post("/chat", json=body())
        assert repeat.json() == response.json()
        assert model.messages.create.await_count == 1


@pytest.mark.asyncio
async def test_unsafe_tool_is_recorded_before_execution_and_not_replayed(services):
    memory, orch, model, http = services
    writes = []

    async def write(req, args):
        marker = await memory.get_turn_receipt("u", "c", "one")
        assert marker["response"]["error_code"] == "tool_outcome_unknown"
        assert not marker["response"]["retryable"]
        writes.append(args)
        return {"success": True}

    orch.set_shared_tools({"write": AgentToolSpec("write", "test", {"type": "object"}, write, retry_safe=False)})
    model.messages.create.side_effect = [
        SimpleNamespace(content=[{"type": "tool_use", "id": "w", "name": "write", "input": {}}]),
        RuntimeError("lost model response"), RuntimeError("fallback down"),
    ]
    first = await http.post("/chat", json=body())
    assert first.status_code == 503 and not first.json()["retryable"]
    model.messages.create.side_effect = None
    repeat = await http.post("/chat", json=body())
    assert repeat.json() == first.json()
    assert len(writes) == 1 and model.messages.create.await_count == 2


@pytest.mark.asyncio
async def test_repeated_write_within_one_model_tool_loop_executes_once(services):
    memory, orch, model, http = services
    write = AsyncMock(return_value={"success": True})
    orch.set_shared_tools({"write": AgentToolSpec("write", "test", {"type": "object"}, write, retry_safe=False)})
    model.messages.create.side_effect = [
        SimpleNamespace(content=[{"type": "tool_use", "id": "w1", "name": "write", "input": {}}]),
        SimpleNamespace(content=[{"type": "tool_use", "id": "w2", "name": "write", "input": {}}]),
        text_response("已处理"),
    ]
    response = await http.post("/chat", json=body())
    assert response.status_code == 200 and write.await_count == 1
    trace = await memory.get_trace(response.json()["request_id"])
    assert trace["tool_calls"][1]["success"] is False


@pytest.mark.asyncio
async def test_unsafe_tool_timeout_preserves_non_replayable_receipt(services, monkeypatch):
    memory, orch, model, http = services
    calls = 0

    async def generate(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return SimpleNamespace(content=[{"type": "tool_use", "id": "w", "name": "write", "input": {}}])
        await asyncio.Event().wait()

    write = AsyncMock(return_value={"success": True})
    orch.set_shared_tools({"write": AgentToolSpec("write", "test", {"type": "object"}, write, retry_safe=False)})
    model.messages.create.side_effect = generate
    original_timeout = asyncio.timeout
    monkeypatch.setattr(api.asyncio, "timeout", lambda seconds: original_timeout(.2))
    first = await http.post("/chat", json=body())
    assert first.status_code == 504
    repeat = await http.post("/chat", json=body())
    assert repeat.status_code == 503 and not repeat.json()["retryable"]
    assert write.await_count == 1 and calls == 2
    assert len(await memory.store.get_turns_after("u", "c", 0)) == 0


@pytest.mark.asyncio
async def test_concurrent_retries_execute_once_and_bind_authenticated_identity(services, monkeypatch):
    memory, orch, model, http = services
    token = "test-token-with-at-least-24-characters"
    monkeypatch.setenv("ECHOMIND_API_TOKENS", json.dumps({token: {"user_id": "real", "role": "user"}}))
    headers = {"Authorization": "Bearer " + token}
    first, second = await asyncio.gather(*(http.post("/chat", json=body(), headers=headers) for _ in range(2)))
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json() and model.messages.create.await_count == 1
    assert len(await memory.store.get_turns_after("real", "c", 0)) == 1
    assert len(await memory.store.get_turns_after("u", "c", 0)) == 0
    assert (await http.get("/trace/tools", headers=headers)).status_code == 403
    assert (await http.post("/chat", json=body())).status_code == 401


@pytest.mark.asyncio
async def test_chat_passes_internal_semantics_and_unknown_entity_updates(services):
    from core.intent_recognizer import BusinessAnalysis
    memory, orch, model, http = services
    message = "我用壶铃，目标从减脂改成增肌"
    analysis = BusinessAnalysis.from_dict({
        "questions": [{"text": message, "topic": "training", "needs_clarification": False, "health_assessment": False}],
        "entities": {"equipment": ["壶铃"], "goal": ["增肌"]},
    }, message)
    orch.recognize_intent = AsyncMock(return_value=IntentResult(
        IntentCategory.TRAINING, .95, UrgencyLevel.LOW, "training", analysis.entities, "test", 0, analysis=analysis))
    orch._execute = AsyncMock(wraps=orch._execute)
    response = await http.post("/chat", json=body(message))
    assert response.status_code == 200
    assert response.json()["entities"]["equipment"] == ["壶铃"]
    assert response.json()["entities"]["goal"] == ["增肌"]
    assert orch._execute.call_args.args[0].analysis is analysis
    assert "analysis" not in response.json()


@pytest.mark.asyncio
async def test_http_timing_includes_memory_commit_and_metrics_endpoint_works(services, monkeypatch):
    memory, orch, model, http = services
    original_commit = memory.commit_turn

    async def delayed_commit(*args, **kwargs):
        await asyncio.sleep(.05)
        return await original_commit(*args, **kwargs)

    monkeypatch.setattr(memory, "commit_turn", delayed_commit)
    response = await http.post("/chat", json=body())
    total = float(response.headers["Server-Timing"].split("=")[1])
    assert total >= response.json()["latency_ms"] + 20
    metrics = await http.get("/metrics")
    assert metrics.status_code == 200
