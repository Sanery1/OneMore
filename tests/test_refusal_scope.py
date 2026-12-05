import pytest

from core.citations import RetrievedSource, check_citations

EXCERPT = "肌肉在保持恒定长度的情况下产生主动力"
SOURCES = [RetrievedSource("测试教材", "肌肉收缩", "parent-1", 0.8, EXCERPT)]
REFUSALS = ("教材未覆盖这方面内容。", "资料没有提及这个细节。", "教材未记载该动作。")
CLAIM = "这是一条有证据的结论。"
EVIDENCE = f"{CLAIM}「{EXCERPT}」[1]"


def check(text, *, sources=SOURCES):
    return check_citations(text, len(SOURCES), require_evidence=True, sources=sources)


def test_single_refusal_empties_both_layers():
    result = check(REFUSALS[0])

    assert result.unsupported
    assert result.sourced == result.synthesis == ()
    assert result.omitted == 0 and result.text == ""


@pytest.mark.parametrize("text", ["", "。！？", "[1]\n[9]"])
def test_no_substantive_statements_is_unsupported(text):
    result = check(text)

    assert result.unsupported
    assert result.sourced == result.synthesis == ()
    assert result.omitted == 0 and result.text == ""


@pytest.mark.parametrize("count", [2, 3])
def test_all_sentences_are_refusals(count):
    result = check("\n".join(REFUSALS[:count]))

    assert result.unsupported
    assert result.sourced == result.synthesis == ()
    assert result.omitted == 0 and result.text == ""


@pytest.mark.parametrize(("model_text", "synthesis", "visible"), [
    (f"{EVIDENCE}\n{REFUSALS[0]}", REFUSALS[:1], f"{CLAIM}[1]\n{REFUSALS[0]}"),
    (f"{REFUSALS[0]}\n{EVIDENCE}", REFUSALS[:1], f"{REFUSALS[0]}\n{CLAIM}[1]"),
    (f"{REFUSALS[0]}\n{EVIDENCE}\n{REFUSALS[1]}", REFUSALS[:2], f"{REFUSALS[0]}\n{CLAIM}[1]\n{REFUSALS[1]}"),
], ids=["trailing", "leading", "two-refusals"])
def test_verified_answer_preserves_surrounding_refusal_sentences(model_text, synthesis, visible):
    result = check(model_text)

    assert not result.unsupported
    assert result.sourced == (f"{CLAIM}[1]",)
    assert result.synthesis == synthesis
    assert result.cited == 1 and result.omitted == len(synthesis)
    assert result.text == visible


def test_refusal_phrase_inside_a_verified_sentence_stays_sourced():
    result = check(f"{REFUSALS[0]}「{EXCERPT}」[1]")

    assert not result.unsupported
    assert result.text == f"{REFUSALS[0]}[1]"
    assert result.sourced == (result.text,)
    assert result.synthesis == () and result.omitted == 0


@pytest.mark.parametrize("statements", [
    ("第一句没有引用。", "第二句也没有引用。"),
    ("这句有内容但没有引用。", REFUSALS[0]),
], ids=["content-only", "content-with-refusal"])
def test_non_refusal_content_without_evidence_still_stays_in_synthesis(statements):
    result = check("\n".join(statements))

    assert not result.unsupported
    assert result.sourced == ()
    assert result.synthesis == statements
    assert result.omitted == len(statements)
    assert result.text == "\n".join(statements)


@pytest.mark.parametrize(("text", "unsupported"), [
    (REFUSALS[0], True),
    ("\n".join(REFUSALS), True),
    ("[1]", True),
    (f"{EVIDENCE}\n{REFUSALS[0]}", False),
    (f"{REFUSALS[0]}「{EXCERPT}」[1]", False),
    (f"没有引用的正文。\n{REFUSALS[0]}", False),
])
def test_verbatim_and_legacy_share_the_refusal_decision(text, unsupported):
    assert check(text).unsupported is unsupported
    assert check(text, sources=None).unsupported is unsupported
