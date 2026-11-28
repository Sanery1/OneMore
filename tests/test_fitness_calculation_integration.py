"""复用现有HTTP替身，验证计算接线、评测及CLI；不连接真实存储或模型。"""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from test_chat_reliability import services, body
from test_fitness_calculators import analysis, response, call, text
from agents.agent_orchestrator import AgentOrchestrator, AgentType, OrchestratorResult
from agents.tools import build_fitness_tools
from core.intent_recognizer import IntentCategory, IntentResult, UrgencyLevel
from tooling.tool_manager import MCPToolManager
from tooling.fitness import TOOL_DEFINITIONS, register_fitness_tools
from evaluation.evaluator import EndToEndEvaluator, QualityScores
import api.main as api


def recognized(task):
    return IntentResult(IntentCategory.FITNESS_GENERAL, .95, UrgencyLevel.LOW,
                        "fitness_general", {}, "calculator", 0, analysis=task)


@pytest.mark.asyncio
async def test_http_calculation_receipt_and_redis_trace_redaction(services):
    memory, orch, model, http = services
    manager = MCPToolManager(api_key="test")
    orch.set_shared_tools(build_fitness_tools(manager))
    orch.recognize_intent = AsyncMock(return_value=recognized(analysis()))
    model.messages.create.side_effect = [response(call(height_cm=180, weight_kg=75)), text()]
    payload = body("计算BMI", request_id="calculation")
    first = await http.post("/chat", json=payload)
    repeat = await http.post("/chat", json=payload)
    assert first.status_code == repeat.status_code == 200
    data = first.json()
    assert data == repeat.json() and "23.15" in data["response"]
    assert data["knowledge_used"] is False and data["tools_used"] == ["calculate_bmi"]
    assert manager._tools["calculate_bmi"].stats.total == 1
    trace = await memory.get_trace(data["request_id"])
    assert trace["tool_calls"][0]["input"] == "[REDACTED]"
    assert orch.get_tool_trace(data["request_id"])["tool_calls"][0]["calculation_result"] == "[REDACTED]"


def test_refresh_preserves_local_tools_in_live_and_eval_managers(monkeypatch):
    manager = MCPToolManager(api_key="test")
    live = AgentOrchestrator(api_key="test")
    evaluate = AgentOrchestrator(api_key="test")
    fork = manager.fork()
    monkeypatch.setattr(api, "_tool_manager", manager)
    monkeypatch.setattr(api, "_eval_tool_manager", fork)
    monkeypatch.setattr(api, "_orchestrator", live)
    monkeypatch.setattr(api, "_eval_orchestrator", evaluate)
    monkeypatch.setattr(api, "_mcp_client", None)
    api._refresh_agent_tools()
    original = manager._tools["calculate_bmi"]
    api._refresh_agent_tools()
    assert manager._tools["calculate_bmi"] is original
    assert TOOL_DEFINITIONS.keys() <= manager._tools.keys() & fork._tools.keys()
    assert TOOL_DEFINITIONS.keys() <= evaluate._pool[AgentType.GENERAL][0].get_tools().keys()
    assert fork._tools["calculate_bmi"].stats is not original.stats


@pytest.mark.asyncio
async def test_evaluator_rejects_named_but_failed_calculation():
    ev = EndToEndEvaluator.__new__(EndToEndEvaluator)
    trace = {"tool_name": "calculate_bmi", "task_id": "calc_1", "source": "local_calculation",
             "success": True, "result_success": False}
    result = OrchestratorResult("r", "伪造结果", AgentType.GENERAL, IntentCategory.FITNESS_GENERAL,
                                tools_used=["calculate_bmi"], tool_traces=[trace])
    async def execute(req):
        req.analysis = analysis()
        return result
    ev._orchestrator = SimpleNamespace(run=execute)
    ev._judge = SimpleNamespace(judge=AsyncMock(return_value=QualityScores(1, 1, 1, 1)))
    rows = await ev._evaluate_dialog_case({"question": "计算BMI", "required_tools": ["calculate_bmi"]}, 0)
    checks = rows[0].metadata["deterministic_checks"]
    assert checks["tools"] is True
    assert checks["calculation_tools"] is False and checks["calculation_tasks"] is False
    assert rows[0].passed is False


@pytest.mark.asyncio
async def test_invalid_formula_inputs_do_not_open_circuit_breaker():
    manager = MCPToolManager(api_key="test")
    register_fitness_tools(manager)
    args = dict(height_cm=180, weight_kg=75, age_years=17, sex="male")
    for _ in range(6):
        result = await manager.call("estimate_body_fat", args)
        assert not result.success and "18–83" in result.error
    assert (await manager.call("estimate_body_fat", {**args, "age_years": 30})).success
    assert manager._tools["estimate_body_fat"].breaker.state.value == "closed"


@pytest.mark.asyncio
async def test_cli_uses_registered_local_calculators(monkeypatch, capsys):
    import agents.agent_orchestrator as orchestration
    import memory.conversation_memory as memory_module
    import tooling.knowledge_base as knowledge_module
    import tooling.mcp_client as mcp_module
    orch = AgentOrchestrator(api_key="test")
    orch._intent_recognizer.recognize = AsyncMock(return_value=recognized(analysis()))
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=[
        response(call(height_cm=180, weight_kg=75)), text()])))
    orch._pool[AgentType.GENERAL][0]._client = client
    monkeypatch.setattr(orchestration, "AgentOrchestrator", lambda **kwargs: orch)
    context = SimpleNamespace(recent_messages=[], to_prompt_text=lambda: "")
    memory = SimpleNamespace(get_context=AsyncMock(return_value=context), add_message=AsyncMock(), close=AsyncMock())
    monkeypatch.setattr(memory_module, "MemoryManager", lambda **kwargs: memory)
    monkeypatch.setattr(knowledge_module, "KnowledgeBase", lambda **kwargs: SimpleNamespace(search_handler=AsyncMock()))
    class Bridge:
        def __init__(self, manager, configs, on_change):
            self.on_change = on_change
        def agent_tools(self):
            return {}
        async def start(self):
            self.on_change()
        async def close(self):
            pass
    monkeypatch.setattr(mcp_module, "StandardMCPClient", Bridge)
    monkeypatch.setattr(api, "_anthropic_cfg", lambda: {"api_key": "test", "model": "test"})
    monkeypatch.setenv("MCP_EXTERNAL_ENABLED", "false")
    replies = iter(["计算BMI", "quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(replies))
    await api._cli()
    assert "23.15" in capsys.readouterr().out
    assert memory.add_message.await_count == 2
