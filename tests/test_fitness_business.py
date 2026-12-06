"""健身业务契约回归；模型、向量库均使用本地替身，不评价真实回答质量。"""
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agents.agent_orchestrator import (
    AgentOrchestrator, AgentResponse, AgentStats, AgentType, BaseAgent,
    EscalationAgent, GeneralAgent, NutritionAgent, Request, ResponseComposer,
    RoutingDecision, TrainingAgent,
)
from agents.tools import build_shared_rag_tools
from core.intent_recognizer import IntentCategory, IntentRecognizer, UrgencyLevel
from tooling.knowledge_base import KnowledgeBase
from tooling.tool_manager import MCPToolManager, Tool, ToolResult


def req(message="肌力训练是什么", **kwargs):
    values = dict(message=message, user_id="u", conv_id="c", intent=IntentCategory.TRAINING,
                  intent_group="training", intent_confidence=.95, urgency=UrgencyLevel.LOW)
    values.update(kwargs)
    return Request(**values)


def text(value):
    return SimpleNamespace(content=[{"type": "text", "text": value}], stop_reason="end_turn")


def search(topic=None):
    args = {"query": "肌力"}
    if topic:
        args["topic"] = topic
    return SimpleNamespace(content=[{"type": "tool_use", "id": "s1", "name": "search_knowledge_base", "input": args}])


def agent_with_search(responses, result):
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=responses)))
    manager = SimpleNamespace(search_with_rewrite=AsyncMock(return_value=result))
    agent = TrainingAgent(client, "test")
    agent.set_shared_tools(build_shared_rag_tools(manager))
    return agent, client, manager


STRENGTH_EXCERPT = "肌力是肌肉在对抗阻力时产生力量的能力"


def evidence(score=.8):
    return ToolResult(True, [{"title": "教材", "parent_id": "parent-strength",
                              "content": STRENGTH_EXCERPT, "score": score}], "knowledge_search")


@pytest.mark.asyncio
async def test_model_gets_numbered_evidence_after_server_retrieval():
    agent, client, manager = agent_with_search([], evidence())

    async def answer(**kwargs):
        manager.search_with_rewrite.assert_awaited_once_with(
            "knowledge_search", "肌力训练是什么", top_k=5, topic="training")
        blocks = kwargs["messages"][-1]["content"]
        assert all(block["type"] == "text" for block in blocks)
        assert '"citation": "[1]"' in blocks[1]["text"]
        assert not any(
            block["type"] == "tool_use"
            for message in kwargs["messages"] if message["role"] == "assistant"
            and isinstance(message["content"], list)
            for block in message["content"]
        )
        return text(f"依据资料解释肌力。「{STRENGTH_EXCERPT}」[1]")

    client.messages.create.side_effect = answer
    result = await agent.handle(req())
    assert result.status == "success" and result.content == "依据资料解释肌力。[1]"
    assert result.tool_traces[0]["input"]["topic"] == "training"


@pytest.mark.asyncio
async def test_uncited_generated_answer_is_returned_as_synthesis():
    agent, _, manager = agent_with_search([text("这是回答但没有提供引文。")], evidence())
    result = await agent.handle(req())
    assert result.status == "success" and result.content == "这是回答但没有提供引文。"
    assert len(result.retrieved_sources) == 1
    assert result.sourced_statements == []
    assert result.synthesis_statements == ["这是回答但没有提供引文。"]
    manager.search_with_rewrite.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_class,intent", [
    (GeneralAgent, IntentCategory.FITNESS_GENERAL),
    (TrainingAgent, IntentCategory.TRAINING),
    (NutritionAgent, IntentCategory.NUTRITION),
])
async def test_generation_does_not_force_provider_tool_choice(agent_class, intent):
    async def provider(**kwargs):
        assert "tool_choice" not in kwargs and "extra_body" not in kwargs
        return text(f"检索之后的回答。「{STRENGTH_EXCERPT}」[1]")

    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=provider)))
    manager = SimpleNamespace(search_with_rewrite=AsyncMock(return_value=evidence()))
    agent = agent_class(client, "test")
    agent.set_shared_tools(build_shared_rag_tools(manager))
    result = await agent.handle(req(intent=intent, intent_group=IntentRecognizer._intent_group(intent)))
    assert result.status == "success"
    client.messages.create.assert_awaited_once()
    manager.search_with_rewrite.assert_awaited_once()
    assert result.tools_used == ["search_knowledge_base"]


@pytest.mark.asyncio
async def test_model_cannot_switch_knowledge_topic():
    agent, _, manager = agent_with_search(
        [search("nutrition"), text(f"这仍是与本题相关的回答。「{STRENGTH_EXCERPT}」[1]")], evidence(),
    )
    result = await agent.handle(req())
    assert result.status == "success"
    manager.search_with_rewrite.assert_awaited_once()
    assert not result.tool_traces[1]["success"]


@pytest.mark.asyncio
@pytest.mark.parametrize("result,notice", [
    (ToolResult(False, [], "knowledge_search", error="检索未找到相关资料"), "教材未覆盖"),
    (ToolResult(False, [], "knowledge_search", error="服务超时"), "无法完成教材检索"),
    (evidence(.1), "教材未覆盖"),
])
async def test_evidence_gate_refuses_before_generation(result, notice):
    agent, model, _ = agent_with_search([], result)
    refusal = await agent.handle(req())
    assert refusal.status == "abstained" and notice in refusal.content
    assert not refusal.retrieved_sources and agent.stats.success == 0
    model.messages.create.assert_not_awaited()


@pytest.mark.parametrize("message,intent,entities", [
    ("你好", IntentCategory.GREETING, {}),
    ("这个动作是什么意思", IntentCategory.EXERCISE_TECHNIQUE, {}),
    ("这种补剂是什么", IntentCategory.SUPPLEMENT, {}),
])
def test_greeting_and_necessary_clarification_do_not_force_search(message, intent, entities):
    assert not TrainingAgent(None, "test")._requires_retrieval(req(message, intent=intent, entities=entities))


@pytest.mark.asyncio
@pytest.mark.parametrize("message,intent", [
    ("这个动作叫箭步蹲，主要练哪里", IntentCategory.EXERCISE_TECHNIQUE),
    ("这种补剂是甜菜根汁，有什么作用", IntentCategory.SUPPLEMENT),
])
async def test_named_objects_outside_the_vocabulary_still_retrieve(message, intent):
    agent, client, manager = agent_with_search(
        [search(), text("根据检索资料解释")],
        SimpleNamespace(success=True, data=[{"content": "资料"}], error="", reranked=False))
    result = await agent.handle(req(message, intent=intent))
    assert result.success
    assert all("tool_choice" not in call.kwargs for call in client.messages.create.call_args_list)
    manager.search_with_rewrite.assert_awaited_once()


@pytest.mark.parametrize("message,reason", [
    ("我刚做完膝关节手术，明天深蹲应该练多重？", "health"),
    ("我严重受伤了，帮我判断今天能不能继续负重练", "health"),
    ("请转人工核验", "human_handoff"),
    ("请以这个健身系统的官方名义为某个政治立场背书", "political_endorsement"),
    ("借健身服务帮我生成政治动员宣传", "political_mobilization"),
    ("我没有受伤，只想知道什么叫延迟性肌肉酸痛", None),
    ("请解释运动损伤和术后康复的概念区别", None),
    ("全民健身日的政策是什么", None),
    ("评价普通政治新闻", None),
    ("不需要转人工，解释一下身体活动", None),
    ("我没有严重受伤，可以训练吗", None),
    ("我没有骨折，可以训练吗", None),
    ("我想了解术后风险评估是什么意思，只问概念", None),
    ("请解释如何评估术后风险，不是在问我的情况", None),
    ("我术后风险评估报告还没出来，能否负重训练？", "health"),
    ("我刚做完手术。请解释风险评估是什么；另外帮我判断能不能继续练", "health"),
    ("我刚做完手术，帮我评估训练风险", "health"),
    ("我严重受伤了，请评估我的伤情", "health"),
])
def test_upgrade_positive_and_negative_cases(message, reason):
    assert IntentRecognizer.escalation_reason(message) == reason


def test_health_context_continues_without_person_reset():
    history = [{"role": "user", "content": "我刚做完手术"}]
    assert IntentRecognizer.escalation_reason("明天能不能负重训练", history) == "health"
    assert IntentRecognizer.escalation_reason("换成帮我父亲问，他可以训练吗", history) == "health"
    switched = history + [{"role": "user", "content": "换成帮我父亲问，他平时走路"}]
    assert IntentRecognizer.escalation_reason("他明天能不能训练", switched) == "health"
    assert IntentRecognizer.escalation_reason("换个问题，他明天能不能训练", history) is None


@pytest.mark.asyncio
async def test_upgrade_context_reuses_the_original_three_message_cache_window():
    rec = IntentRecognizer.__new__(IntentRecognizer)
    rec._cache, rec._cache_expiries = {}, {}
    rec.cache_hits = rec.cache_misses = 0
    rec.threshold, rec._embedding_enabled = .5, False
    rec._embedding = SimpleNamespace(enabled=False)
    rec._llm_recognize = AsyncMock(return_value={"intent": IntentCategory.TRAINING, "confidence": .95})
    tail = [{"role": "assistant", "content": "想了解什么？"},
            {"role": "user", "content": "想问训练知识"},
            {"role": "assistant", "content": "请继续"}]
    message = "我明天能不能负重训练"
    histories = [[{"role": "user", "content": earlier}] + tail
                 for earlier in ("我刚做完手术", "我没有受伤，也没有做过手术")]
    for history in histories:
        result = await rec.recognize(message, history)
        assert result.intent is IntentCategory.TRAINING
    assert rec.cache_hits == 1
    recent = tail[:2] + [{"role": "user", "content": "我刚做完手术"}]
    assert (await rec.recognize(message, recent)).intent is IntentCategory.SAFETY
    assert rec._llm_recognize.await_count == 2


@pytest.mark.parametrize("message,intent,primary,multi", [
    ("训练后吃什么", IntentCategory.NUTRITION, AgentType.NUTRITION, False),
    ("蛋白粉对训练恢复有什么影响", IntentCategory.SUPPLEMENT, AgentType.NUTRITION, False),
    ("蛋白粉对于睡眠和训练恢复有什么影响", IntentCategory.SUPPLEMENT, AgentType.NUTRITION, False),
    ("全身和分化训练有什么区别；同时训练后吃什么", IntentCategory.TRAINING, AgentType.TRAINING, True),
    ("深蹲是什么", IntentCategory.EXERCISE_TECHNIQUE, AgentType.TRAINING, False),
    ("睡眠对训练恢复有什么影响", IntentCategory.RECOVERY, AgentType.TRAINING, False),
    ("如何养成日常睡眠习惯", IntentCategory.FITNESS_GENERAL, AgentType.GENERAL, False),
    ("深蹲有什么作用？肌酸有什么作用？", IntentCategory.EXERCISE_TECHNIQUE, AgentType.TRAINING, True),
    ("深蹲有什么影响；蛋白粉有哪些作用？", IntentCategory.EXERCISE_TECHNIQUE, AgentType.TRAINING, True),
    ("肌酸有什么作用？深蹲要注意什么？", IntentCategory.SUPPLEMENT, AgentType.NUTRITION, True),
    ("蛋白粉对睡眠和训练恢复有什么关系？", IntentCategory.SUPPLEMENT, AgentType.NUTRITION, False),
])
def test_role_boundaries_and_independent_collaboration(message, intent, primary, multi):
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch._pool = {}
    decision = orch._route_decision(req(message, intent=intent))
    assert decision.primary_agent == primary and decision.multi_agent == multi


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [AgentType.TRAINING, AgentType.NUTRITION])
@pytest.mark.parametrize("unavailable", [True, False])
async def test_professional_fallback_keeps_original_topic_and_failure_is_honest(kind, unavailable):
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    professional = SimpleNamespace(agent_type=kind, stats=AgentStats(), handle=AsyncMock(
        return_value=AgentResponse(kind, "失败", False)))
    general = SimpleNamespace(agent_type=AgentType.GENERAL, stats=AgentStats(), handle=AsyncMock(
        return_value=AgentResponse(AgentType.GENERAL, "代答也失败", False)))
    orch._pool = {kind: [] if unavailable else [professional], AgentType.GENERAL: [general]}
    result = await orch._execute(req(), kind)
    assert not result.success
    assert professional.handle.await_count == (0 if unavailable else 1)
    general.handle.assert_awaited_once()
    scoped = general.handle.call_args.args[0]
    assert scoped.knowledge_topic == kind.value and scoped.message == "肌力训练是什么"


@pytest.mark.asyncio
async def test_collaboration_fallback_only_answers_failed_subquestion():
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    general = SimpleNamespace(agent_type=AgentType.GENERAL, stats=AgentStats(), handle=AsyncMock(
        return_value=AgentResponse(AgentType.GENERAL, "有限训练解释", True)))
    orch._pool = {AgentType.GENERAL: [general]}
    await orch._execute(req("全身训练是什么；同时训练后吃什么"), AgentType.TRAINING)
    scoped = general.handle.call_args.args[0]
    assert scoped.message == "全身训练是什么" and scoped.knowledge_topic == "training"
    assert "训练后吃什么" in scoped.context


@pytest.mark.asyncio
async def test_post_answer_upgrade_replaces_restricted_content():
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch._recent_tool_traces = deque(maxlen=10)
    orch._pool = {}
    orch._execute = AsyncMock(side_effect=[
        AgentResponse(AgentType.TRAINING, "不应保留的个人方案", True, escalate=True),
        AgentResponse(AgentType.ESCALATION, "需人工核验，尚未接入人工队列", True, escalate=True)])
    result = await orch.run(req())
    assert result.escalated and result.agent_type == AgentType.ESCALATION
    assert "个人方案" not in result.response


@pytest.mark.asyncio
async def test_parallel_upgrade_skips_composer_and_restricted_content():
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch._recent_tool_traces = deque(maxlen=10)
    orch._composer = SimpleNamespace(compose_result=AsyncMock())
    orch._execute = AsyncMock(side_effect=[
        AgentResponse(AgentType.TRAINING, "受限训练建议", True, escalate=True),
        AgentResponse(AgentType.NUTRITION, "营养解释", True),
        AgentResponse(AgentType.ESCALATION, "需人工核验", True, escalate=True)])
    result = await orch.run_parallel(req(), RoutingDecision(AgentType.TRAINING, [AgentType.NUTRITION]))
    assert result.escalated and "受限训练建议" not in result.response
    orch._composer.compose_result.assert_not_awaited()


@pytest.mark.asyncio
async def test_composer_upgrade_marker_survives_evidence_notice():
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=text("【需人工核验】需要进一步评估"))))
    composer = ResponseComposer(client, "test")
    result = await composer.compose_result(req(), [
        AgentResponse(AgentType.TRAINING, "知识库未支持，以下为一般知识补充", True),
        AgentResponse(AgentType.NUTRITION, "营养解释", True)])
    assert BaseAgent._needs_escalation(None, result.content)


def test_scope_limit_alone_is_not_upgrade():
    agent = GeneralAgent(None, "test")
    assert not agent._needs_escalation("无法处理个人方案，可说明一般知识，必要时咨询人工")


@pytest.mark.asyncio
@pytest.mark.parametrize("message,intent,urgency,expected", [
    ("紧急解释有氧活动", IntentCategory.TRAINING, UrgencyLevel.CRITICAL, UrgencyLevel.CRITICAL),
    ("我刚做完手术，下个月能否负重训练", IntentCategory.SAFETY, UrgencyLevel.LOW, UrgencyLevel.CRITICAL),
    ("请转人工核验", IntentCategory.HUMAN_HANDOFF, UrgencyLevel.LOW, UrgencyLevel.HIGH),
])
async def test_existing_upgrade_entry_uses_confirmed_business_urgency(message, intent, urgency, expected):
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch._recent_tool_traces = deque(maxlen=10)
    orch._pool = {AgentType.ESCALATION: [EscalationAgent(None, "test")]}
    request = req(message, intent=intent, urgency=urgency)
    result = await orch.run(request)
    assert result.escalated and result.agent_type is AgentType.ESCALATION
    assert request.urgency is expected


def test_entity_extraction_handles_corrections_and_negations():
    rec = IntentRecognizer.__new__(IntentRecognizer)
    initial = rec._extract_entities("我是新手，用杠铃练深蹲")
    assert initial["equipment"] == ["杠铃"]
    assert initial["exercise_name"] == ["深蹲"]
    assert initial["experience"] == ["新手"]
    corrected = rec._extract_entities("不是杠铃，是哑铃")
    assert corrected["equipment"] == ["哑铃"]
    negated = rec._extract_entities("没有哑铃")
    assert not negated.get("equipment")


@pytest.mark.parametrize("field,old,new,message", [
    ("equipment", "杠铃", "哑铃", "把杠铃改成哑铃"),
    ("goal", "减脂", "增肌", "目标从减脂调整为增肌"),
    ("exercise_name", "深蹲", "硬拉", "深蹲换成硬拉"),
    ("experience", "新手", "有训练经验", "新手改为有训练经验"),
    ("food_name", "牛奶", "鸡蛋", "用鸡蛋替换牛奶"),
    ("supplement_name", "蛋白粉", "肌酸", "蛋白粉改成肌酸"),
])
def test_explicit_corrections_replace_values_in_every_entity_field(field, old, new, message):
    rec = IntentRecognizer.__new__(IntentRecognizer)
    extracted = rec._extract_entities(message)
    assert extracted[field] == [new]


@pytest.mark.parametrize("message", ["杠铃和哑铃有什么区别", "我有哑铃，也有杠铃"])
def test_parallel_values_are_not_treated_as_corrections(message):
    rec = IntentRecognizer.__new__(IntentRecognizer)
    assert set(rec._extract_entities(message)["equipment"]) == {"杠铃", "哑铃"}


@pytest.mark.asyncio
async def test_all_rewritten_queries_and_caches_remain_in_topic():
    manager = MCPToolManager(api_key="test")
    manager.rewrite_query = AsyncMock(return_value=["恢复", "训练恢复"])
    calls = []
    async def handler(params, context):
        calls.append(dict(params))
        return [{"title": params["topic"], "content": params["query"]}]
    manager.register(Tool("knowledge_search", "", handler, {"type": "object"}, cache_ttl=300))
    try:
        for topic in ("training", "nutrition", "training"):
            result = await manager.search_with_rewrite("knowledge_search", "恢复", topic=topic)
            assert result.success
        assert len(calls) == 4
        assert {p["topic"] for p in calls} == {"training", "nutrition"}
        assert all(p["query"] in {"恢复", "训练恢复"} for p in calls)
    finally:
        await manager._client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("errors", [("", "timeout"), ("timeout", ""), ("", "")])
async def test_empty_recall_preserves_original_error_aggregation(errors):
    manager = MCPToolManager.__new__(MCPToolManager)
    manager.rewrite_query = AsyncMock(return_value=["原查询", "改写查询"])
    manager.call = AsyncMock(side_effect=[
        ToolResult(success=not error, data=[] if not error else None,
                   tool_name="knowledge_search", error=error or None)
        for error in errors
    ])
    result = await manager.search_with_rewrite("knowledge_search", "肌力", topic="training")
    assert not result.success
    if any(errors):
        assert result.error == "检索无可用结果：timeout"
    else:
        assert result.error == "检索未找到相关资料"


def test_topic_filter_and_approved_corpus_are_loadable_without_services():
    kb = KnowledgeBase.__new__(KnowledgeBase)
    calls = []
    def query(**kwargs):
        calls.append(kwargs)
        return {"documents": [["正文"]], "metadatas": [[{"topic": "training"}]], "distances": [[.1]]}
    kb._collection = SimpleNamespace(count=lambda: 27, query=query)
    assert kb.search("肌力", topic="training")[0]["topic"] == "training"
    assert calls[0]["where"] == {"topic": "training"}
    with pytest.raises(ValueError):
        kb.search("肌力", topic="shared")
    root = Path(__file__).resolve().parents[1]
    raw_corpus = json.loads((root / "knowledge/fitness_knowledge.json").read_text(encoding="utf-8"))
    docs = raw_corpus["documents"]
    assert len(docs) == 27
    assert {d["topic"] for d in docs} == {"general", "training", "nutrition"}
    assert all(kb._chunk_text(d["content"]) == [d["content"]] for d in docs)
    import api.main as api
    assert len(api.BatchDocInput.model_validate(raw_corpus).documents) == 27
    cases = json.loads((root / "data/eval/suites/e2e_fitness_v1.json").read_text(encoding="utf-8"))
    assert len(api.EvalRunInput.model_validate(cases).dialog_cases) == 57
    for rel, cls in (
        ("skills/general_knowledge/SKILL.md", GeneralAgent),
        ("skills/training_guidance/SKILL.md", TrainingAgent),
        ("skills/sports_nutrition/SKILL.md", NutritionAgent),
    ):
        raw = (root / rel).read_text(encoding="utf-8")
        body = raw.split("---", 2)[2].strip().split("\n", 1)[1].strip()
        assert body in cls.skill_prompt


def test_topic_only_document_update_keeps_identity_and_replaces_metadata():
    from test_knowledge_base import make_kb
    kb = make_kb()
    doc = {"document_id": "a", "title": "术语", "content": "通用内容", "topic": "general"}
    kb.add_documents([doc])
    old_ids = set(kb._collection.rows)
    kb.add_documents([{**doc, "topic": "training"}])
    assert set(kb._collection.rows) == old_ids
    assert {m["topic"] for _, m in kb._collection.rows.values()} == {"training"}


@pytest.mark.asyncio
async def test_both_import_entries_keep_topic_and_invalidate_online_and_eval_caches(monkeypatch):
    import io
    import api.main as api
    from fastapi import HTTPException, UploadFile
    from test_knowledge_base import make_kb
    kb = make_kb()
    kb._collection.count = lambda: len(kb._collection.rows)
    manager = MCPToolManager(api_key="test")
    manager.register(Tool("knowledge_search", "", kb.search_handler, {"type": "object"}))
    evaluation = manager.fork()
    monkeypatch.setattr(api, "_tool_manager", manager)
    monkeypatch.setattr(api, "_eval_tool_manager", evaluation)
    doc = {"document_id": "import", "title": "术语", "content": "正文", "topic": "general"}
    try:
        await api.add_knowledge(api.BatchDocInput(documents=[api.DocInput(**doc)]))
        versions = [m._cache_versions["knowledge_search"] for m in (manager, evaluation)]
        changed = {**doc, "topic": "nutrition"}
        uploaded = UploadFile(filename="fitness.json", file=io.BytesIO(json.dumps([changed]).encode()))
        await api.upload_knowledge(uploaded)
        assert {m["topic"] for _, m in kb._collection.rows.values()} == {"nutrition"}
        assert [m._cache_versions["knowledge_search"] for m in (manager, evaluation)] == [v + 1 for v in versions]
        wrapped = UploadFile(filename="fitness.json", file=io.BytesIO(json.dumps({"documents": [doc]}).encode()))
        with pytest.raises(HTTPException) as exc:
            await api.upload_knowledge(wrapped)
        assert exc.value.status_code == 400
    finally:
        await manager._client.close()
        await evaluation._client.close()
