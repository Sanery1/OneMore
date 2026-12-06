import asyncio
import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from agents.agent_orchestrator import (
    AgentCallError,
    AgentProfile,
    AgentResponse,
    AgentType,
    AgentOrchestrator,
    NutritionAgent,
    EscalationAgent,
    GeneralAgent,
    Request,
    ResponseComposer,
    RoutingDecision,
    TrainingAgent,
    build_shared_rag_tools,
)
from core.intent_recognizer import IntentCategory, UrgencyLevel


class FakeClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

        class Messages:
            async def create(inner, **kwargs):
                self.calls.append(kwargs)
                if self.error:
                    raise self.error
                return self.response

        self.messages = Messages()


def make_request(**kwargs):
    values = {
        "message": "有氧和肌力训练有什么区别；同时训练后吃什么",
        "user_id": "u1",
        "conv_id": "c1",
        "intent": IntentCategory.EXERCISE_TECHNIQUE,
        "intent_group": "training",
        "urgency": UrgencyLevel.HIGH,
        "intent_confidence": 0.92,
        "entities": {"equipment": ["哑铃"]},
    }
    values.update(kwargs)
    return Request(**values)


def test_agent_profiles_have_distinct_contracts_and_generation_config():
    assert isinstance(GeneralAgent.profile, AgentProfile)
    assert GeneralAgent.profile.role != TrainingAgent.profile.role
    assert TrainingAgent.profile.workflow != NutritionAgent.profile.workflow
    assert TrainingAgent.profile.temperature < GeneralAgent.profile.temperature
    assert "search_knowledge_base" in GeneralAgent.profile.tool_scope
    assert "search_knowledge_base" in TrainingAgent.profile.tool_scope
    assert "search_knowledge_base" in NutritionAgent.profile.tool_scope


def test_domain_agents_build_different_role_packets():
    req = make_request()
    general_packet = GeneralAgent(FakeClient(), "test-model")._build_role_packet(req)
    training_packet = TrainingAgent(FakeClient(), "test-model")._build_role_packet(req)
    nutrition_packet = NutritionAgent(FakeClient(), "test-model")._build_role_packet(req)

    assert "knowledge_topic" in general_packet
    assert "known_fields" in training_packet
    assert "response_mode" in nutrition_packet
    assert general_packet != training_packet != nutrition_packet


def test_escalation_agent_is_a_real_non_llm_handoff_node():
    client = FakeClient()
    agent = EscalationAgent(client, "test-model")

    result = asyncio.run(agent.handle(make_request(
        intent=IntentCategory.HUMAN_HANDOFF,
        urgency=UrgencyLevel.CRITICAL,
    )))

    assert result.success is True
    assert result.escalate is True
    assert "需人工核验" in result.content
    assert client.calls == []


def test_composer_fallback_preserves_primary_and_supporting_results():
    composer = ResponseComposer(FakeClient(error=RuntimeError("provider down")), "test-model")
    req = make_request()
    responses = [
        AgentResponse(AgentType.TRAINING, "先掌握深蹲的基础动作要点。", True),
        AgentResponse(AgentType.NUTRITION, "训练后可适量补充优质蛋白质和碳水。", True),
    ]

    content = asyncio.run(composer.compose(req, responses))

    assert content.startswith("先掌握深蹲的基础动作要点。")
    assert "补充说明" in content
    assert "优质蛋白质" in content


def test_routing_decision_can_target_escalation_pool():
    # Keep this assertion close to the public data contract used by the API.
    decision = RoutingDecision(
        primary_agent=AgentType.ESCALATION,
        reason="critical request",
        confidence=1.0,
    )
    assert decision.agent_types == [AgentType.ESCALATION]
    assert not decision.multi_agent


def test_composite_request_routes_explicit_nutrition_signal_as_supporting_agent():
    orchestrator = AgentOrchestrator.__new__(AgentOrchestrator)
    orchestrator._pool = {
        AgentType.GENERAL: [GeneralAgent(FakeClient(), "test")],
        AgentType.TRAINING: [TrainingAgent(FakeClient(), "test")],
        AgentType.NUTRITION: [NutritionAgent(FakeClient(), "test")],
    }

    decision = orchestrator._route_decision(make_request())

    assert decision.primary_agent is AgentType.TRAINING
    assert decision.supporting_agents == [AgentType.NUTRITION]
    assert decision.multi_agent is True


def test_agent_tool_scopes_are_real_and_isolated():
    general_tools = set(GeneralAgent(FakeClient(), "test-model").get_tools())
    training_tools = set(TrainingAgent(FakeClient(), "test-model").get_tools())
    nutrition_tools = set(NutritionAgent(FakeClient(), "test-model").get_tools())
    escalation_tools = set(EscalationAgent(FakeClient(), "test-model").get_tools())

    assert general_tools == {"inspect_request_context", "suggest_required_fields"}
    assert training_tools == set()
    assert nutrition_tools == set()
    assert escalation_tools == {"create_handoff_summary"}
    assert not general_tools & training_tools
    assert not training_tools & nutrition_tools


def test_shared_rag_tool_is_available_to_all_agents():
    class RagManager:
        async def search_with_rewrite(self, tool_name, query, top_k=5, topic=None):
            return type(
                "Result",
                (),
                {"success": True, "data": [{"title": "力量训练原则", "content": "建议每周至少安排 2 天抗阻训练"}], "reranked": True},
            )()

    shared = build_shared_rag_tools(RagManager())

    general = GeneralAgent(FakeClient(), "test-model")
    training = TrainingAgent(FakeClient(), "test-model")
    nutrition = NutritionAgent(FakeClient(), "test-model")
    escalation = EscalationAgent(FakeClient(), "test-model")

    for agent in (general, training, nutrition):
        agent.set_shared_tools(shared)
        tools = agent.get_tools()
        assert "search_knowledge_base" in tools


def test_tool_input_validation_rejects_unknown_fields():
    agent = TrainingAgent(FakeClient(), "test-model")
    spec = build_shared_rag_tools(None)["search_knowledge_base"]

    try:
        agent._validate_tool_input(spec, {"query": "肌力", "secret": "nope"})
    except ValueError as exc:
        assert "不允许的工具参数" in str(exc)
    else:
        raise AssertionError("unknown tool fields should be rejected")


def test_tool_use_round_trip_executes_only_whitelisted_tool():
    class ToolUseBlock:
        type = "tool_use"
        id = "toolu_1"
        name = "search_knowledge_base"
        input = {"query": "肌力", "topic": "training"}

    class TextBlock:
        type = "text"
        text = "已根据肌力训练资料给出动作要点。"

    class ToolClient:
        def __init__(self):
            self.calls = []
            self.responses = [
                type("Response", (), {"content": [ToolUseBlock()]})(),
                type("Response", (), {"content": [TextBlock()]})(),
            ]

        class Messages:
            def __init__(self, owner):
                self.owner = owner

            async def create(self, **kwargs):
                self.owner.calls.append(kwargs)
                return self.owner.responses.pop(0)

        @property
        def messages(self):
            return self.Messages(self)

    client = ToolClient()
    agent = TrainingAgent(client, "test-model")
    agent.set_shared_tools(build_shared_rag_tools(RagManager()))
    response = asyncio.run(agent.handle(make_request(intent=IntentCategory.GREETING)))

    assert response.success is True
    assert response.tools_used == ["search_knowledge_base"]
    assert len(response.tool_traces) == 1
    assert response.tool_traces[0]["tool_name"] == "search_knowledge_base"
    assert response.tool_traces[0]["input"] == {"query": "肌力", "topic": "training"}
    assert response.tool_traces[0]["success"] is True
    assert len(client.calls) == 2
    assert {tool["name"] for tool in client.calls[0]["tools"]} == {
        "search_knowledge_base",
    }
    assert "tool_result" in str(client.calls[1]["messages"])


TRAINING_EXCERPT = "训练动作需要结合个人能力控制活动范围"


def test_concurrent_requests_keep_tool_traces_isolated():
    class ToolUseBlock:
        type = "tool_use"

        def __init__(self, topic):
            self.id = f"toolu_{topic}"
            self.name = "search_knowledge_base"
            self.input = {"query": topic, "topic": "training"}

    class TextBlock:
        type = "text"

        def __init__(self, text):
            self.text = text

    class ConcurrentClient:
        class Messages:
            async def create(inner, **kwargs):
                messages = kwargs["messages"]
                last_content = messages[-1]["content"]
                if isinstance(last_content, list):
                    topic = "硬拉" if "硬拉" in str(last_content) else "深蹲"
                    await asyncio.sleep(0)
                    return type("Response", (), {"content": [TextBlock(f"{topic} 解答完成。「{TRAINING_EXCERPT}」[1]")]})()
                topic = "硬拉" if "硬拉" in str(last_content) else "深蹲"
                await asyncio.sleep(0.01 if topic == "深蹲" else 0)
                return type("Response", (), {"content": [ToolUseBlock(topic)]})()

        def __init__(self):
            self.messages = self.Messages()

    async def run_both():
        agent = TrainingAgent(ConcurrentClient(), "test-model")
        agent.set_shared_tools(build_shared_rag_tools(RagManager()))
        return await asyncio.gather(
            agent.handle(make_request(message="深蹲怎么练", entities={"movement": ["深蹲"]})),
            agent.handle(make_request(message="硬拉怎么练", entities={"movement": ["硬拉"]})),
        )

    first, second = asyncio.run(run_both())
    assert first.tool_traces[0]["input"] == {"query": "深蹲怎么练", "topic": "training"}
    assert second.tool_traces[0]["input"] == {"query": "硬拉怎么练", "topic": "training"}


class RagManager:
    async def search_with_rewrite(self, tool_name, query, top_k=5, topic=None):
        return SimpleNamespace(success=True, data=[{"title": query, "content": TRAINING_EXCERPT, "parent_id": query, "score": .8}], reranked=False, error="")


def test_composer_disables_thinking_and_uses_larger_token_budget():
    fake_resp = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="合并后的自洽回答。")],
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=100, output_tokens=50),
    )
    client = FakeClient(response=fake_resp)
    composer = ResponseComposer(client, "deepseek-flash")
    req = make_request(message="请分别解释有氧和肌力训练的区别，以及蛋白质和蛋白补充剂的关系。")
    responses = [
        AgentResponse(AgentType.TRAINING, "有氧与肌力训练区别说明。", True),
        AgentResponse(AgentType.NUTRITION, "蛋白质与蛋白补充剂关系说明。", True),
    ]

    result = asyncio.run(composer.compose_result(req, responses))

    assert result.content == "合并后的自洽回答。"
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["max_tokens"] >= 2000
    assert call.get("extra_body") == {"thinking": {"type": "disabled"}}
    assert "互相推辞" in call["messages"][0]["content"]


@pytest.mark.parametrize("second_text,second_stop,status", [
    ("重试后返回完整回答。", "end_turn", "success"),
    ("重试后返回部分回答。", "max_tokens", "partial"),
    ("", "max_tokens", "failed"),
])
def test_agent_retries_empty_max_tokens_once_with_only_the_budget_changed(second_text, second_stop, status):
    from monitor.tracing import RequestTrace, trace_context

    client = FakeClient()
    client.messages.create = AsyncMock(side_effect=[
        SimpleNamespace(content=[{"type": "thinking", "thinking": "runtime"}], stop_reason="max_tokens",
                        usage=SimpleNamespace(input_tokens=80, output_tokens=900)),
        SimpleNamespace(content=[{"type": "text", "text": second_text}], stop_reason=second_stop,
                        usage=SimpleNamespace(input_tokens=80, output_tokens=66)),
    ])
    agent = GeneralAgent(client, "test-model")
    req = make_request(message="你好，今天想聊聊。", intent=IntentCategory.GREETING,
                       intent_group="general", entities={})
    trace = RequestTrace(request_id="length-retry")
    with trace_context(trace):
        if status == "failed":
            with pytest.raises(AgentCallError, match="模型未返回有效回复"):
                asyncio.run(agent._call_llm(req))
        else:
            result = asyncio.run(agent._call_llm(req))
            assert (result.content, result.status) == (second_text, status)
    first, second = (call.kwargs for call in client.messages.create.await_args_list)
    assert second == {**first, "max_tokens": 2 * agent.profile.max_tokens}
    spans = [span for span in trace.to_dict()["spans"] if span["kind"] == "llm_call"]
    assert [(span["attributes"]["stop_reason"], span["output_tokens"]) for span in spans] == [
        ("max_tokens", 900), (second_stop, 66),
    ]
    assert [span["attributes"]["max_tokens"] for span in spans] == [first["max_tokens"], second["max_tokens"]]


@pytest.mark.parametrize("first_text,second_text,expected_status", [
    ("汇总已有一段内容。", None, "partial"),
    ("", "重试后返回完整汇总。", "success"),
    ("", "", "success"),
])
def test_composer_returns_truncated_text_or_retries_empty_max_tokens(first_text, second_text, expected_status):
    client = FakeClient()
    replies = [SimpleNamespace(content=[first_text], stop_reason="max_tokens")]
    if second_text is not None:
        replies.append(SimpleNamespace(content=[second_text], stop_reason="end_turn" if second_text else "max_tokens"))
    client.messages.create = AsyncMock(side_effect=replies)
    composer = ResponseComposer(client, "test-model")
    responses = [
        AgentResponse(AgentType.TRAINING, "训练 Agent 的内容。", True),
        AgentResponse(AgentType.NUTRITION, "营养 Agent 的内容。", True),
    ]

    result = asyncio.run(composer.compose_result(make_request(), responses))

    assert result.status == expected_status
    assert client.messages.create.await_count == len(replies)
    if second_text is not None:
        first, second = (call.kwargs for call in client.messages.create.await_args_list)
        assert second == {**first, "max_tokens": 2 * first["max_tokens"]}
    assert result.content == (first_text or second_text or "训练 Agent 的内容。\n\n补充说明：\n营养 Agent 的内容。")


def test_parallel_collaboration_injects_anti_disclaimer_note_and_restraint_prompt():
    captured_contexts = []

    class RecordingAgent(TrainingAgent):
        async def handle(self, req: Request) -> AgentResponse:
            captured_contexts.append((self.agent_type, req.message, req.context))
            return AgentResponse(self.agent_type, f"{self.agent_type.value} ok", True)

    orchestrator = AgentOrchestrator.__new__(AgentOrchestrator)
    t_agent = RecordingAgent(FakeClient(), "test")
    n_agent = RecordingAgent(FakeClient(), "test")
    n_agent.agent_type = AgentType.NUTRITION
    orchestrator._pool = {
        AgentType.GENERAL: [GeneralAgent(FakeClient(), "test")],
        AgentType.TRAINING: [t_agent],
        AgentType.NUTRITION: [n_agent],
        AgentType.ESCALATION: [EscalationAgent(FakeClient(), "test")],
    }
    compose_resp = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="统一汇总输出")],
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=80, output_tokens=30),
    )
    orchestrator._composer = ResponseComposer(FakeClient(response=compose_resp), "test")
    orchestrator._shared_tools = {}
    orchestrator._recent_tool_traces = []

    req = make_request(
        message="请分别解释有氧和肌力训练的区别，以及蛋白质和蛋白补充剂的关系。",
        intent=IntentCategory.TRAINING,
        intent_group="training",
    )
    decision = orchestrator._route_decision(req)
    assert decision.multi_agent is True
    result = asyncio.run(orchestrator.run_parallel(req, decision))

    assert result.response == "统一汇总输出"
    assert len(captured_contexts) == 2
    for _, _, ctx in captured_contexts:
        assert "多专业并行协作" in ctx
        assert "不要写" in ctx

    sys_prompt = t_agent._build_system_prompt(make_request(message="刚才说错了，不是杠铃，是哑铃。"))
    assert "仅更正前提条件" in sys_prompt
    assert t_agent._evaluate_retrieval_gate(make_request(message="刚才说错了，不是杠铃，是哑铃。")) == (False, "pure_correction_exempt")
    assert t_agent._evaluate_retrieval_gate(make_request(message="我是刚开始训练的人，只有哑铃。")) == (False, "pure_background_exempt")
    assert t_agent._evaluate_retrieval_gate(make_request(message="刚才说错了，不是杠铃，是哑铃，哑铃划船要点有哪些？"))[0] is True
    assert t_agent._evaluate_retrieval_gate(make_request(message="我刚入门只有哑铃，应该怎么练背？"))[0] is True


def test_agent_span_records_retrieval_gating_decision_and_reason():
    from monitor.tracing import RequestTrace, trace_context

    fake_resp = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="收到，已更新为哑铃，请问具体想了解哪个动作？")],
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=60, output_tokens=20),
    )
    agent = TrainingAgent(FakeClient(response=fake_resp), "test-model")
    trace = RequestTrace(request_id="req-p0-gate")
    with trace_context(trace):
        resp = asyncio.run(agent.handle(make_request(message="刚才说错了，不是杠铃，是哑铃。")))

    assert resp.success is True
    assert resp.tools_used == []
    agent_spans = [s for s in trace.spans if s.name == "agent:training"]
    assert len(agent_spans) == 1
    assert agent_spans[0].attributes["retrieval_required"] is False
    assert agent_spans[0].attributes["retrieval_gating_reason"] == "pure_correction_exempt"

