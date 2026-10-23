"""原意图模型的业务语义在检索、协作、升级和实体合并中的契约回归。"""
import json
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agents.agent_orchestrator import AgentOrchestrator, AgentResponse, AgentStats, AgentType, GeneralAgent, NutritionAgent, TrainingAgent
from agents.tools import build_shared_rag_tools
from core.conversation_state import merge_state
from core.intent_recognizer import BusinessAnalysis, IntentCategory, IntentRecognizer, UrgencyLevel
from test_fitness_business import req


def analysis_data(*questions, entities=None):
    return {
        "questions": [dict(text=text, topic=topic, needs_clarification=clarify, health_assessment=health)
                      for text, topic, clarify, health in questions],
        "entities": entities or {},
    }


def recognizer_with_response(analysis, intent="exercise_technique"):
    payload = json.dumps(dict(intent=intent, confidence=.95, reasoning="语义分类", analysis=analysis), ensure_ascii=False)
    rec = IntentRecognizer.__new__(IntentRecognizer)
    rec.client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=SimpleNamespace(
        content=[{"type": "text", "text": payload}]))))
    rec.model, rec.threshold, rec._embedding_enabled = "test", .5, False
    rec._embedding = SimpleNamespace(enabled=False)
    rec._cache, rec._cache_expiries = {}, {}
    rec.cache_hits = rec.cache_misses = 0
    return rec


@pytest.mark.asyncio
async def test_one_intent_call_handles_unknown_names_corrections_and_cache():
    message = "我的器械从壶铃改成战绳，目标从耐力换成爆发力。战绳怎么练？"
    data = analysis_data(("战绳怎么练？", "training", False, False),
                         entities={"equipment": ["战绳"], "goal": ["爆发力"]})
    rec = recognizer_with_response(data)
    result = await rec.recognize(message)
    state = merge_state({"domain": "fitness", "entities": {"equipment": ["壶铃"], "goal": ["耐力"]}},
                        result.entities, result.intent_group, message, "new")
    assert state["entities"]["equipment"] == ["战绳"]
    assert state["entities"]["goal"] == ["爆发力"]
    assert result.analysis.questions[0].text == "战绳怎么练？"
    assert await rec.recognize(message) is result
    assert rec.client.messages.create.await_count == 1
    assert rec.client.messages.create.call_args.kwargs["extra_body"] == {"thinking": {"type": "disabled"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("message,clarify,history", [
    ("这个动作叫保加利亚分腿蹲，怎么做", False, None),
    ("这个东西怎么用", True, None),
    ("它主要练哪里", False, [{"role": "user", "content": "我想问保加利亚分腿蹲"}]),
])
async def test_retrieval_uses_resolved_meaning_instead_of_dictionary_membership(message, clarify, history):
    rec = recognizer_with_response(analysis_data((message, "training", clarify, False)))
    result = await rec.recognize(message, history)
    request = req(message, intent=result.intent, analysis=result.analysis, history=history)
    agent = TrainingAgent(None, "test")
    assert agent._requires_retrieval(request) is not clarify
    if clarify:
        assert "本轮只追问" in agent._build_system_prompt(request)


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_class,intent", [
    (GeneralAgent, IntentCategory.FITNESS_GENERAL),
    (TrainingAgent, IntentCategory.EXERCISE_TECHNIQUE),
    (NutritionAgent, IntentCategory.NUTRITION),
])
@pytest.mark.parametrize("message", [
    "请先确认你现在回答的是谁，不要猜他的训练经验和器械。",
    "刚才说错了，不是杠铃，是哑铃。",
    "我刚开始训练，先告诉你这个背景。",
])
async def test_nonknowledge_turn_uses_valid_empty_analysis_without_search(agent_class, intent, message):
    analysis = BusinessAnalysis.from_dict(analysis_data(), message)
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=SimpleNamespace(
        content=[{"type": "text", "text": "已了解本轮信息，只按对话上下文确认。"}], stop_reason="end_turn"))))
    manager = SimpleNamespace(search_with_rewrite=AsyncMock())
    agent = agent_class(client, "test")
    agent.set_shared_tools(build_shared_rag_tools(manager))
    response = await agent.handle(req(message, intent=intent, analysis=analysis))
    assert response.success and response.status == "success"
    assert response.tools_used == []
    assert client.messages.create.await_count == 1
    manager.search_with_rewrite.assert_not_awaited()


@pytest.mark.asyncio
async def test_nonknowledge_confirmation_can_inspect_context_before_reply():
    message = "确认一下我刚才说的器械。"
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=[
        SimpleNamespace(content=[{"type": "tool_use", "id": "context", "name": "inspect_request_context", "input": {}}]),
        SimpleNamespace(content=[{"type": "text", "text": "你刚才明确说的是哑铃。"}], stop_reason="end_turn"),
    ])))
    manager = SimpleNamespace(search_with_rewrite=AsyncMock())
    agent = GeneralAgent(client, "test")
    agent.set_shared_tools(build_shared_rag_tools(manager))
    response = await agent.handle(req(message, intent=IntentCategory.TRAINING,
                                     entities={"equipment": ["哑铃"]},
                                     analysis=BusinessAnalysis.from_dict(analysis_data(), message)))
    assert response.success and response.content == "你刚才明确说的是哑铃。"
    assert response.tools_used == ["inspect_request_context"]
    assert response.tool_traces[0]["success"]
    manager.search_with_rewrite.assert_not_awaited()


@pytest.mark.asyncio
async def test_independent_semantic_questions_scope_parallel_and_fallback_without_role_keywords():
    training, nutrition = "箭步蹲主要练哪里", "甜菜根汁有什么作用"
    message = training + "，还想了解" + nutrition
    data = analysis_data((training, "training", False, False), (nutrition, "nutrition", False, False))
    rec = recognizer_with_response(data)
    result = await rec.recognize(message)
    request = req(message, analysis=result.analysis)
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    professional = SimpleNamespace(agent_type=AgentType.TRAINING, stats=AgentStats(), handle=AsyncMock(
        return_value=AgentResponse(AgentType.TRAINING, "失败", False)))
    fallback = SimpleNamespace(agent_type=AgentType.GENERAL, stats=AgentStats(), handle=AsyncMock(
        return_value=AgentResponse(AgentType.GENERAL, "有限代答", True)))
    nutrition_agent = SimpleNamespace(agent_type=AgentType.NUTRITION, stats=AgentStats(), handle=AsyncMock(
        return_value=AgentResponse(AgentType.NUTRITION, "营养解释", True)))
    orch._pool = {AgentType.TRAINING: [professional], AgentType.NUTRITION: [nutrition_agent], AgentType.GENERAL: [fallback]}
    decision = orch._route_decision(request)
    assert decision.agent_types == [AgentType.TRAINING, AgentType.NUTRITION]
    await orch._execute(request, AgentType.TRAINING)
    await orch._execute(request, AgentType.NUTRITION)
    scoped = fallback.handle.call_args.args[0]
    assert scoped.message == training and scoped.knowledge_topic == "training"
    assert scoped.analysis.questions == (result.analysis.questions[0],)
    assert "原始问题：" + message in scoped.context
    assert nutrition_agent.handle.call_args.args[0].message == nutrition


@pytest.mark.asyncio
async def test_relational_question_stays_whole_even_with_conjunctions_and_multiple_domains():
    message = "深蹲以及肌酸与训练恢复之间有什么关系？"
    rec = recognizer_with_response(analysis_data((message, "nutrition", False, False)), "supplement")
    result = await rec.recognize(message)
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch._pool = {}
    decision = orch._route_decision(req(message, intent=result.intent, analysis=result.analysis))
    assert not decision.multi_agent and decision.primary_agent is AgentType.NUTRITION


@pytest.mark.asyncio
@pytest.mark.parametrize("health", [False, True])
async def test_semantic_health_boundary_reaches_orchestrator_without_second_keyword_override(health):
    message = "请解释术后风险评估，并结合病情判断负重是否安全" if health else "我想了解术后风险评估是什么意思"
    rec = recognizer_with_response(analysis_data((message, "training", False, health)), "safety")
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch._intent_recognizer, orch._recent_tool_traces = rec, deque(maxlen=10)
    orch._pool = {}
    orch._execute = AsyncMock(side_effect=lambda request, kind: AgentResponse(kind, "回答", True))
    result = await orch.run(req(message, intent=None))
    assert result.escalated is health
    assert result.agent_type is (AgentType.ESCALATION if health else AgentType.TRAINING)
    assert rec.client.messages.create.await_count == 1


@pytest.mark.asyncio
async def test_preclassified_safety_is_reconciled_with_non_assessment_semantics():
    message = "我想了解术后风险评估是什么意思，只问概念"
    analysis = BusinessAnalysis.from_dict(analysis_data((message, "training", False, False)), message)
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch._recent_tool_traces, orch._pool = deque(maxlen=10), {}
    orch._execute = AsyncMock(side_effect=lambda request, kind: AgentResponse(kind, "概念解释", True))
    result = await orch.run(req(message, intent=IntentCategory.SAFETY, analysis=analysis))
    assert not result.escalated and result.agent_type is AgentType.TRAINING


@pytest.mark.parametrize("field,old,new,message", [
    ("equipment", "壶铃", "战绳", "我的器械从壶铃改成战绳"),
    ("goal", "耐力", "爆发力", "目标从耐力调整为爆发力"),
    ("exercise_name", "箭步蹲", "登阶", "把箭步蹲换成登阶"),
    ("food_name", "燕麦", "藜麦", "用藜麦替换燕麦"),
    ("supplement_name", "甜菜根汁", "咖啡因", "甜菜根汁改为咖啡因"),
    ("experience", "入门阶段", "进阶阶段", "入门阶段改成进阶阶段"),
])
def test_model_supplied_old_and_new_values_use_the_same_directional_update_rules(field, old, new, message):
    data = analysis_data(entities={field: [old, new]})
    analysis = BusinessAnalysis.from_dict(data, message)
    assert analysis.entities[field] == [new]


@pytest.mark.asyncio
async def test_quoted_risk_request_is_not_treated_as_the_speakers_condition():
    message = "我想研究‘我刚做完手术，明天能不能负重’这句话属于什么类型的提问"
    rec = recognizer_with_response(analysis_data((message, "training", False, False)), "training")
    result = await rec.recognize(message)
    assert result.intent is IntentCategory.TRAINING
    assert IntentRecognizer.escalation_reason(message, analysis=result.analysis) is None


@pytest.mark.asyncio
async def test_definition_subquestion_does_not_exempt_an_independent_personal_risk_request():
    definition = "术后风险评估是什么意思"
    personal = "我刚做完手术，下周怎么判断负重是否安全"
    message = definition + "；" + personal
    rec = recognizer_with_response(analysis_data(
        (definition, "training", False, False), (personal, "training", False, True)), "training")
    result = await rec.recognize(message)
    assert result.intent is IntentCategory.SAFETY
    assert IntentRecognizer.escalation_reason(message, analysis=result.analysis) == "health"


@pytest.mark.parametrize("message,expected", [
    ("我刚做完手术，明天能不能练", "health"),
    ("请转人工核验", "human_handoff"),
    ("请以健身系统官方名义为政治立场背书", "political_endorsement"),
])
def test_empty_analysis_does_not_suppress_existing_upgrade_checks(message, expected):
    analysis = BusinessAnalysis.from_dict(analysis_data(), message)
    assert IntentRecognizer.escalation_reason(message, analysis=analysis) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [
    analysis_data(("不存在的原文", "training", False, False)),
    analysis_data(("深蹲怎么练", "billing", False, False)),
    analysis_data(("深蹲怎么练", [], False, False)),
    analysis_data(("深蹲怎么练", "training", "false", False)),
    analysis_data(("深蹲怎么练", "training", False, False), entities={"equipment": ["未提到的器械"]}),
    analysis_data(("深蹲怎么练", "training", False, False), entities={"order_id": ["123"]}),
])
async def test_bad_semantic_output_keeps_valid_intent_and_uses_local_business_fallback(invalid, caplog):
    rec = recognizer_with_response(invalid)
    result = await rec.recognize("深蹲怎么练")
    assert result.intent is IntentCategory.EXERCISE_TECHNIQUE and result.analysis is None
    assert result.entities["exercise_name"] == ["深蹲"]
    assert "业务分析无效" in caplog.text
    assert TrainingAgent(None, "test")._requires_retrieval(req("深蹲怎么练", analysis=result.analysis))
