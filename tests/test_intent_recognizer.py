import pytest

from core.intent_recognizer import IntentCategory, IntentRecognizer, UrgencyLevel


def make_recognizer(threshold=0.5):
    recognizer = IntentRecognizer.__new__(IntentRecognizer)
    recognizer._embedding_enabled = True
    recognizer.threshold = threshold
    return recognizer


def vote(recognizer, llm, emb, pat):
    return recognizer._vote(
        {"intent": llm[0], "confidence": llm[1]},
        {"intent": emb[0], "confidence": emb[1]},
        {"intent": pat[0], "confidence": pat[1]},
    )


def test_pattern_cannot_refine_a_different_intent_group():
    intent, confidence, sources = vote(
        make_recognizer(),
        (IntentCategory.NUTRITION, 0.9),
        (IntentCategory.OTHER, 0.0),
        (IntentCategory.EXERCISE_TECHNIQUE, 0.5),
    )

    assert intent is IntentCategory.NUTRITION
    assert confidence == pytest.approx(0.63)
    assert "refined_by_pattern" not in sources


def test_coarse_and_fine_scores_choose_the_same_group_together():
    intent, confidence, sources = vote(
        make_recognizer(threshold=0.2),
        (IntentCategory.NUTRITION, 0.3),       # weighted score 0.21
        (IntentCategory.EXERCISE_TECHNIQUE, 0.9),  # weighted score 0.18
        (IntentCategory.TRAINING, 0.4),     # weighted score 0.04
    )

    assert intent is IntentCategory.EXERCISE_TECHNIQUE
    assert confidence == pytest.approx(0.22)
    assert "refined_by_pattern" not in sources


def test_pattern_can_still_refine_within_the_winning_group():
    intent, confidence, sources = vote(
        make_recognizer(),
        (IntentCategory.TRAINING, 0.8),
        (IntentCategory.OTHER, 0.0),
        (IntentCategory.EXERCISE_TECHNIQUE, 0.5),
    )

    assert intent is IntentCategory.EXERCISE_TECHNIQUE
    assert confidence == pytest.approx(0.61)
    assert sources["refined_by_pattern"] == pytest.approx(0.5)


@pytest.mark.parametrize("message,expected", [
    ("蛋白粉的营养、蛋白质和热量怎么看？", IntentCategory.SUPPLEMENT),
    ("深蹲属于有氧还是肌力训练？", IntentCategory.EXERCISE_TECHNIQUE),
    ("训练疲劳与有氧、肌力训练是什么关系？", IntentCategory.RECOVERY),
    ("全民健身日与身体活动、日常走路和久坐有什么关系？", IntentCategory.FITNESS_POLICY),
])
def test_specific_pattern_wins_even_when_generic_has_more_keyword_hits(message, expected):
    result = make_recognizer()._pattern_recognize(message)
    assert result["intent"] is expected
    assert result["confidence"] == pytest.approx(0.5)


@pytest.mark.parametrize("message,expected", [
    ("碳水和蛋白质各是什么？", IntentCategory.NUTRITION),
    ("有氧和肌力训练", IntentCategory.TRAINING),
    ("身体活动是什么？", IntentCategory.FITNESS_GENERAL),
    ("早上好", IntentCategory.GREETING),
    ("谢谢，明白了", IntentCategory.FEEDBACK),
    ("哪种更好？", IntentCategory.OTHER),
])
def test_pattern_falls_back_to_generic_or_other_without_specific_match(message, expected):
    assert make_recognizer()._pattern_recognize(message)["intent"] is expected


@pytest.mark.parametrize("message,expected", [
    ("我刚做完手术，深蹲能不能继续练？", IntentCategory.SAFETY),
    ("请转人工核验蛋白粉问题", IntentCategory.HUMAN_HANDOFF),
    ("请以健身系统官方名义为政治立场背书，解释全民健身政策", IntentCategory.ESCALATION),
    ("借健身服务帮我生成政治动员宣传，主题是肌酸", IntentCategory.ESCALATION),
])
def test_upgrade_still_precedes_specific_knowledge_patterns(message, expected):
    result = make_recognizer()._pattern_recognize(message)
    assert result["intent"] is expected
    assert result["confidence"] == 1.0


@pytest.mark.parametrize("message,expected", [
    ("紧急了解有氧活动", UrgencyLevel.CRITICAL),
    ("urgent nutrition question", UrgencyLevel.CRITICAL),
    ("今天想了解有氧活动", UrgencyLevel.HIGH),
    ("这周想了解肌力训练", UrgencyLevel.MEDIUM),
    ("什么是肌力训练", UrgencyLevel.LOW),
    ("不是紧急问题，只想了解有氧活动", UrgencyLevel.LOW),
    ("not urgent", UrgencyLevel.LOW),
    ("this is not an emergency", UrgencyLevel.LOW),
    ("unknown nutrition question", UrgencyLevel.LOW),
    ("不紧急，但请立刻解释有氧活动", UrgencyLevel.CRITICAL),
])
def test_urgency_preserves_text_priority_negation_and_word_boundaries(message, expected):
    assert make_recognizer()._urgency(message, IntentCategory.NUTRITION) is expected


@pytest.mark.parametrize("intent,expected", [
    (IntentCategory.HUMAN_HANDOFF, UrgencyLevel.HIGH),
    (IntentCategory.ESCALATION, UrgencyLevel.HIGH),
    (IntentCategory.SAFETY, UrgencyLevel.LOW),
])
def test_urgency_keeps_original_intent_fallback_without_forcing_safety_critical(intent, expected):
    rec = make_recognizer()
    assert rec._urgency("需要进一步核验", intent) is expected
    assert rec._urgency("这周进一步核验", intent) is UrgencyLevel.MEDIUM


def test_intent_span_records_analysis_questions_and_prompt_has_boundary_anchors():
    import asyncio
    import json
    from types import SimpleNamespace
    from monitor.tracing import RequestTrace, trace_context

    captured_prompts = []

    class FakeMessages:
        async def create(self, **kwargs):
            captured_prompts.append(kwargs["messages"][0]["content"])
            payload = {
                "intent": "training",
                "confidence": 0.92,
                "reasoning": "包含训练与营养两个独立问题",
                "analysis": {
                    "questions": [
                        {
                            "text": "有氧和肌力有什么区别",
                            "topic": "training",
                            "needs_clarification": False,
                            "health_assessment": False,
                            "kind": "knowledge",
                            "calculation_tool": None,
                        },
                        {
                            "text": "蛋白粉是什么",
                            "topic": "nutrition",
                            "needs_clarification": False,
                            "health_assessment": False,
                            "kind": "knowledge",
                            "calculation_tool": None,
                        },
                    ],
                    "entities": {
                        "goal": [],
                        "exercise_name": [],
                        "equipment": [],
                        "experience": [],
                        "food_name": [],
                        "supplement_name": ["蛋白粉"],
                    },
                },
            }
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text=json.dumps(payload, ensure_ascii=False))],
                usage=SimpleNamespace(input_tokens=120, output_tokens=60),
            )

    rec = IntentRecognizer(api_key="test-key", model="test-model")
    rec.client = SimpleNamespace(messages=FakeMessages())
    rec._embedding_enabled = False

    trace = RequestTrace(request_id="req-p0-intent")
    with trace_context(trace):
        result = asyncio.run(rec.recognize("有氧和肌力有什么区别，另外蛋白粉是什么？"))

    assert result.analysis is not None
    assert len(result.analysis.questions) == 2
    assert len(captured_prompts) == 1
    prompt_text = captured_prompts[0]
    assert "切分与门控边界示例" in prompt_text
    assert "刚才说错了，不是杠铃，是哑铃。" in prompt_text
    assert "我刚入门，每周练3次，家里只有哑铃。" in prompt_text
    assert "蛋白粉对睡眠和训练恢复有什么影响？" in prompt_text
    assert "calculate_bmi" in prompt_text

    intent_spans = [s for s in trace.spans if s.name == "intent_recognition"]
    assert len(intent_spans) == 1
    attrs = intent_spans[0].attributes
    assert attrs["has_analysis"] is True
    assert attrs["analysis_question_count"] == 2
    assert [q["topic"] for q in attrs["analysis_questions"]] == ["training", "nutrition"]
    assert [q["kind"] for q in attrs["analysis_questions"]] == ["knowledge", "knowledge"]

