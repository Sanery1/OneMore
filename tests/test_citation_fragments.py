import pytest

from core.citations import RetrievedSource, check_citations


EXCERPT = "肌肉在保持恒定长度的情况下产生主动力"
SOURCES = [RetrievedSource("测试教材", "肌肉收缩", "parent-1", 0.8, EXCERPT)]


@pytest.mark.parametrize("sentence", [
    "，并且[1]",
    "；教材在股直肌条目中也指出：[1]。",
    "；同一段还以膝伸为例：[2]。",
    "[1]",
    "。[1]",
])
@pytest.mark.parametrize("quoted", [False, True], ids=["bare", "quoted"])
def test_dangling_citation_is_removed_and_excluded_from_verbatim_rate(sentence, quoted):
    if quoted:
        sentence = sentence.replace("[1]", f"「{EXCERPT}」[1]").replace("[2]", f"「{EXCERPT}」[2]")
    result = check_citations(sentence, 2, require_evidence=True, sources=SOURCES * 2)

    assert result.unsupported
    assert result.dropped_fragments == 1
    assert result.dropped_fragment_samples == (sentence[:40],)
    assert result.text == ""
    assert result.sourced == result.synthesis == ()
    assert (result.verbatim_passed, result.verbatim_total, result.verbatim_failed) == (0, 0, ())


@pytest.mark.parametrize("sentence", ["这是完整的一句话。", "但是这说明问题。", "力增加。"])
def test_complete_statement_remains_eligible(sentence):
    legacy = check_citations(f"{sentence}[1]", 1, require_evidence=True)
    verbatim = check_citations(f"{sentence}「{EXCERPT}」[1]", 1, require_evidence=True, sources=SOURCES)

    assert not legacy.unsupported and not verbatim.unsupported
    assert legacy.dropped_fragments == verbatim.dropped_fragments == 0
    assert legacy.sourced == verbatim.sourced == (f"{sentence}[1]",)
    assert verbatim.verbatim_passed == verbatim.verbatim_total == 1


@pytest.mark.parametrize("body,index", [
    ("这种站姿与骨盆位置直接相关：", 2),
    ("导致前倾的原因之一是髋屈肌紧张：", 4),
    ("另一类相关因素是腹部肌力：", 5),
    ("教材对应这类姿势也给出了练习方向：", 1),
])
def test_colon_ending_does_not_make_a_statement_a_fragment(body, index):
    visible = f"{body}[{index}]"
    legacy = check_citations(visible, 5, require_evidence=True)
    verbatim = check_citations(f"{body}「{EXCERPT}」[{index}]", 5, require_evidence=True, sources=SOURCES * 5)

    assert legacy.dropped_fragments == verbatim.dropped_fragments == 0
    assert legacy.sourced == verbatim.sourced == (visible,)


@pytest.mark.parametrize("sources", [None, SOURCES * 8], ids=["legacy", "verbatim"])
def test_fragment_samples_keep_only_the_first_three_and_at_most_forty_characters(sources):
    fragments = ["；" + "未完的连接语" * 8 + "[4]", "，并且[8]", "；此外[2]", "；还有[1]"]
    result = check_citations("\n".join(fragments), 8, require_evidence=True, sources=sources)

    assert result.dropped_fragments == 4
    assert result.dropped_fragment_samples == tuple(sentence[:40] for sentence in fragments[:3])


def test_fragments_are_dropped_without_changing_the_order_or_layers_of_other_statements():
    result = check_citations(
        f"这是有原文支持的完整句子。「{EXCERPT}」[1]\n"
        "，并且[1]\n"
        "这是一条完整但没有引文的结论。\n"
        f"；教材还给出了下列练习方向：「{EXCERPT}」[1]\n"
        "但是这说明问题。[1]",
        1, require_evidence=True, sources=SOURCES,
    )

    assert not result.unsupported
    assert result.dropped_fragments == 2
    assert result.text == "这是有原文支持的完整句子。[1]\n这是一条完整但没有引文的结论。\n但是这说明问题。"
    assert result.sourced == ("这是有原文支持的完整句子。[1]",)
    assert result.synthesis == ("这是一条完整但没有引文的结论。", "但是这说明问题。")
    assert (result.verbatim_passed, result.verbatim_total) == (1, 2)
    assert result.verbatim_failed == ("[1] <无引文>",)


@pytest.mark.parametrize("require_evidence", [True, False])
def test_legacy_hides_dangling_citations_in_either_mode(require_evidence):
    result = check_citations(
        "；教材给出了下列练习方向：[1]\n这是一条完整的有引用结论。[1]",
        1, require_evidence=require_evidence,
    )

    assert result.text == "这是一条完整的有引用结论。[1]"
    assert result.sourced == (result.text,)
    assert result.dropped_fragments == result.cited == 1


def test_short_uncited_text_outside_evidence_mode_is_preserved():
    result = check_citations("好的。", 0, require_evidence=False, sources=[])

    assert result.text == "好的。"
    assert result.dropped_fragments == 0
