"""本地公式、既有工具治理及计算任务分工回归；不调用真实模型。"""
import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tooling.fitness import (TOOL_DEFINITIONS, calculate_bmi, estimate_body_fat,
    calculate_waist_height_ratio, calculate_waist_hip_ratio, calculate_training_volume,
    calculate_pace, convert_nutrition_label, calculate_macro_energy, register_fitness_tools)
from tooling.tool_manager import MCPToolManager, ToolResult
from agents.tools import build_fitness_tools, build_shared_rag_tools, missing_calculations
from agents.agent_orchestrator import (AgentOrchestrator, AgentType, GeneralAgent, NutritionAgent,
    TrainingAgent, Request, RoutingDecision)
from core.intent_recognizer import BusinessAnalysis, IntentCategory, UrgencyLevel
from core.redaction import redact


def response(*blocks):
    return SimpleNamespace(content=list(blocks), stop_reason="end_turn")


def text(content="已完成"):
    return response({"type": "text", "text": content})


def call(name="calculate_bmi", task="calc_1", **args):
    return {"type": "tool_use", "id": task + name, "name": name, "input": {"task_id": task, **args}}


def analysis(message="计算BMI", tool="calculate_bmi", kind="calculation", clarify=False):
    return BusinessAnalysis.from_dict({"questions": [{"text": message, "topic": TOOL_DEFINITIONS[tool][0],
        "kind": kind, "calculation_tool": tool, "needs_clarification": clarify,
        "health_assessment": False}], "entities": {}}, message)


def request(analysis_value=None, **kwargs):
    values = dict(message="计算BMI", user_id="u", conv_id="c", intent=IntentCategory.FITNESS_GENERAL,
                  intent_group="fitness_general", urgency=UrgencyLevel.LOW,
                  analysis=analysis_value if analysis_value is not None else analysis())
    values.update(kwargs)
    return Request(**values)


def agent_with(responses, cls=GeneralAgent):
    manager = MCPToolManager(api_key="test")
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=responses)))
    agent = cls(client, "test")
    agent.set_shared_tools({**build_shared_rag_tools(manager), **build_fitness_tools(manager)})
    return agent, manager, client


def test_all_eight_formulas():
    assert calculate_bmi(180, 75)["value"] == 23.15
    # 体脂使用未舍入BMI：1.2*(75/1.8²)+.23*30-10.8-5.4。
    assert estimate_body_fat(180, 75, 30, "male")["value"] == 18.48
    assert estimate_body_fat(180, 75, 30, "female")["value"] == 29.28
    assert calculate_waist_height_ratio(80, 180)["value"] == .44
    assert calculate_waist_hip_ratio(80, 100)["value"] == .8
    assert calculate_training_volume([{"weight_kg": 20, "reps": 10}, {"weight_kg": 25, "reps": 8}])["value"] == 400
    assert calculate_pace(5000, 1500) == {"value": 300.0, "unit": "s/km", "method": "average_pace",
                                       "is_estimate": False, "speed_kmh": 12.0}
    assert convert_nutrition_label(100, 250, "g", {"protein_g": 8})["nutrients"] == {"protein_g": 20}
    assert calculate_macro_energy(10, 5, 20)["value"] == 165


@pytest.mark.parametrize("function,args", [
    (calculate_bmi, (0, 75)), (calculate_bmi, (180, float("nan"))),
    (calculate_bmi, (True, 75)), (calculate_bmi, (180, float("inf"))),
    (estimate_body_fat, (180, 75, 17, "male")), (estimate_body_fat, (180, 75, 84, "male")),
    (estimate_body_fat, (180, 75, 30, "unknown")), (estimate_body_fat, (180, 200, 30, "male")),
    (calculate_waist_hip_ratio, (80, 0)), (calculate_pace, (-1, 30)),
    (calculate_training_volume, ([{"weight_kg": 20, "reps": 1.5}],)),
    (convert_nutrition_label, (100, 200, "cup", {"protein_g": 5})),
    (convert_nutrition_label, (100, 200, "g", {"unknown": 5})),
    (calculate_macro_energy, (-1, 0, 0)),
])
def test_invalid_values_fail(function, args):
    with pytest.raises((ValueError, OverflowError)):
        function(*args)


def test_import_calculations_without_loading_models_or_storage():
    code = "import sys; from tooling.fitness import calculate_bmi; assert calculate_bmi(180,75)['value']==23.15; assert not any(x in sys.modules for x in ['anthropic','chromadb','redis'])"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.asyncio
async def test_pure_calculation_uses_tool_and_returns_canonical_numbers():
    agent, manager, client = agent_with([
        response(call(height_cm=180, weight_kg=75)), text("BMI是999")])
    result = await agent.handle(request())
    assert result.status == "success" and "23.15" in result.content and "999" not in result.content
    assert result.tools_used == ["calculate_bmi"]
    assert manager.get_stats()["calculate_bmi"]["total"] == 1
    exposed = {t["name"] for t in client.messages.create.call_args_list[0].kwargs["tools"]}
    assert "calculate_pace" not in exposed
    assert "convert_nutrition_label" not in exposed
    assert result.tool_traces[0]["task_id"] == "calc_1"


@pytest.mark.asyncio
async def test_missing_and_failed_tools_cannot_be_reported_as_complete():
    agent, _, _ = agent_with([text("BMI23.15")] * 3)
    result = await agent.handle(request())
    assert result.status == "failed"
    agent, manager, _ = agent_with([response(call(height_cm=180, weight_kg=75)), text(), text()])
    manager.call = AsyncMock(return_value=ToolResult(False, None, "calculate_bmi", error="failure"))
    result = await agent.handle(request())
    assert result.status == "failed" and result.tool_traces[0]["result_success"] is False


@pytest.mark.asyncio
async def test_mixed_task_still_requires_retrieval():
    excerpt = "身体质量指数不能直接区分脂肪与肌肉组织"
    agent, manager, _ = agent_with([response(call(height_cm=180, weight_kg=75)),
        text(f"BMI不能独立代表体脂。「{excerpt}」[1]")])
    manager.search_with_rewrite = AsyncMock(return_value=ToolResult(True, [
        {"title": "教材", "parent_id": "bmi", "content": excerpt, "score": .8},
    ], "knowledge_search"))
    result = await agent.handle(request(analysis(kind="mixed")))
    assert result.status == "success" and "23.15" in result.content
    manager.search_with_rewrite.assert_awaited_once()


@pytest.mark.asyncio
async def test_parameter_clarification_and_background_do_not_calculate():
    agent, _, _ = agent_with([text("请提供身高和体重。")])
    result = await agent.handle(request(analysis(clarify=True)))
    assert not result.tools_used and "身高" in result.content
    agent, _, _ = agent_with([text("已了解。")])
    result = await agent.handle(request(BusinessAnalysis((), {})))
    assert not result.tools_used


@pytest.mark.asyncio
async def test_resume_parameter_reply_and_explicit_correction():
    for message, weight in [("180厘米、75公斤", 75), ("体重改为70公斤，重新算", 70)]:
        task = analysis(message)
        agent, _, _ = agent_with([response(call(height_cm=180, weight_kg=weight)), text()])
        result = await agent.handle(request(task, message=message,
            history=[{"role": "user", "content": "帮我算BMI"}, {"role": "assistant", "content": "请提供身高体重"}]))
        assert str(calculate_bmi(180, weight)["value"]) in result.content
        packet = json.loads(agent._build_role_packet(request(task, message=message)))
        assert packet["questions"][0]["task_id"] == "calc_1"


@pytest.mark.asyncio
async def test_general_fallback_receives_professional_calculator():
    task = analysis("跑步配速", "calculate_pace")
    agent, manager, _ = agent_with([response(call("calculate_pace", distance_m=5000, duration_seconds=1500)), text()])
    orch = AgentOrchestrator(api_key="test", rag_tool_manager=manager)
    orch._pool[AgentType.TRAINING] = []
    orch._pool[AgentType.GENERAL] = [agent]
    result = await orch._execute(request(task), AgentType.TRAINING)
    assert result.status == "success" and "300.0" in result.content
    assert result.tool_traces[0]["agent_type"] == "general"


@pytest.mark.asyncio
@pytest.mark.parametrize("nutrition_fails", [False, True])
async def test_parallel_bmi_pace_and_label_tasks_are_not_lost(nutrition_fails):
    message = "计算BMI；计算配速；换算标签"
    items = []
    for fragment, tool in zip(message.split("；"), ("calculate_bmi", "calculate_pace", "convert_nutrition_label")):
        items.append({"text": fragment, "topic": TOOL_DEFINITIONS[tool][0], "kind": "calculation",
                      "calculation_tool": tool, "needs_clarification": False, "health_assessment": False})
    task = BusinessAnalysis.from_dict({"questions": items, "entities": {}}, message)
    training, manager, _ = agent_with([response(call(height_cm=180, weight_kg=75),
        call("calculate_pace", "calc_2", distance_m=5000, duration_seconds=1500)), text()], TrainingAgent)
    nutrition, _, _ = agent_with([response(call("convert_nutrition_label", "calc_3", reference_amount=100,
        target_amount=250, unit="g", nutrients={"protein_g": 8})), text()], NutritionAgent)
    orch = AgentOrchestrator(api_key="test", rag_tool_manager=manager)
    orch._pool[AgentType.TRAINING] = [training]
    orch._pool[AgentType.NUTRITION] = [nutrition]
    if nutrition_fails:
        nutrition._client.messages.create.side_effect = [text()] * 3
        orch._pool[AgentType.GENERAL] = []
    result = await orch.run_parallel(request(task, message=message), RoutingDecision(AgentType.TRAINING, [AgentType.NUTRITION]))
    if nutrition_fails:
        assert result.status == "partial" and "未完成计算" in result.response
        assert "23.15" in result.response and "300.0" in result.response
        assert [q.task_id for q in missing_calculations(task, result.tool_traces)] == ["calc_3"]
        return
    assert result.status == "success" and not missing_calculations(task, result.tool_traces)
    assert "23.15" in result.response and "300.0" in result.response and "20.0" in result.response


@pytest.mark.asyncio
async def test_two_people_receive_separate_bmi_results():
    message = "我180厘米75公斤，朋友170厘米60公斤，分别算BMI"
    items = [{"text": message, "topic": "general", "kind": "calculation", "calculation_tool": "calculate_bmi",
              "needs_clarification": False, "health_assessment": False} for _ in range(2)]
    task = BusinessAnalysis.from_dict({"questions": items, "entities": {}}, message)
    agent, manager, _ = agent_with([response(call(height_cm=180, weight_kg=75),
        call(task="calc_2", height_cm=170, weight_kg=60)), text()])
    outcome = await agent.handle(request(task, message=message))
    assert outcome.status == "success" and "23.15" in outcome.content and "20.76" in outcome.content
    assert manager._tools["calculate_bmi"].stats.total == 2


def test_repeated_same_tool_requires_distinct_successful_task_ids():
    message = "计算我的BMI；计算朋友的BMI"
    items = [{"text": part, "topic": "general", "kind": "calculation", "calculation_tool": "calculate_bmi",
              "needs_clarification": False, "health_assessment": False} for part in message.split("；")]
    task = BusinessAnalysis.from_dict({"questions": items, "entities": {}}, message)
    trace = {"task_id": "calc_1", "tool_name": "calculate_bmi", "source": "local_calculation",
             "success": True, "result_success": True}
    assert [q.task_id for q in missing_calculations(task, [trace])] == ["calc_2"]


def test_shared_sentence_calculations_keep_source_text_and_distinct_ids():
    message = "30岁男性，算BMI和公式体脂率"
    items = [{"text": message, "topic": "general", "kind": "calculation", "calculation_tool": tool,
              "needs_clarification": False, "health_assessment": False}
             for tool in ("calculate_bmi", "estimate_body_fat")]
    task = BusinessAnalysis.from_dict({"questions": items, "entities": {}}, message)
    assert [q.task_id for q in task.questions] == ["calc_1", "calc_2"]
    items[1] = {**items[1], "text": "30岁男性，算公式体脂率"}
    with pytest.raises(ValueError, match="原文片段"):
        BusinessAnalysis.from_dict({"questions": items, "entities": {}}, message)


@pytest.mark.asyncio
async def test_completed_calculation_does_not_hide_other_parameter_question():
    message = "算BMI和体脂率"
    items = [{"text": message, "topic": "general", "kind": "calculation", "calculation_tool": tool,
              "needs_clarification": clarify, "health_assessment": False}
             for tool, clarify in (("calculate_bmi", False), ("estimate_body_fat", True))]
    task = BusinessAnalysis.from_dict({"questions": items, "entities": {}}, message)
    agent, _, _ = agent_with([response(call(height_cm=180, weight_kg=75)), text("体脂估算还需要年龄和公式性别变量。")])
    result = await agent.handle(request(task, message=message))
    assert "23.15" in result.content and "年龄" in result.content


@pytest.mark.asyncio
async def test_formula_rejection_returns_specific_error_without_inventing_value():
    task = analysis("计算体脂率", "estimate_body_fat")
    agent, _, _ = agent_with([response(call("estimate_body_fat", height_cm=180, weight_kg=75,
                                           age_years=17, sex="male")), text("体脂率999")])
    result = await agent.handle(request(task))
    assert result.status == "failed" and "18–83" in result.content and "999" not in result.content


def test_redaction_masks_body_inputs_and_results_without_mutating_runtime_trace():
    trace = {"tool_name": "calculate_bmi", "input": {"height_cm": 180},
             "calculation_result": {"value": 23.15}, "task_id": "calc_1", "success": True}
    cleaned = redact(trace)
    assert cleaned["input"] == cleaned["calculation_result"] == "[REDACTED]"
    assert trace["input"]["height_cm"] == 180 and cleaned["task_id"] == "calc_1"


@pytest.mark.asyncio
async def test_registration_is_idempotent_and_fork_keeps_separate_stats():
    manager = MCPToolManager(api_key="test")
    register_fitness_tools(manager)
    tool = manager._tools["calculate_bmi"]
    register_fitness_tools(manager)
    assert manager._tools["calculate_bmi"] is tool
    fork = manager.fork()
    result = await fork.call("calculate_bmi", {"height_cm": 180, "weight_kg": 75})
    assert result.success
    assert tool.stats.total == 0 and fork._tools["calculate_bmi"].stats.total == 1
