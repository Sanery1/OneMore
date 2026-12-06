import pytest

from core.citations import RetrievedSource, check_citations, verifiable_coverage

EXCERPT = "肌肉在保持恒定长度的情况下产生主动力"
SOURCES = [RetrievedSource("测试教材", "肌肉收缩", "parent-1", 0.8, EXCERPT)]


def check(text, sources=SOURCES):
    return check_citations(text, 1, require_evidence=True, sources=sources)


def test_all_sourced_sentences_preserve_order_and_punctuation():
    result = check(f"这是第一条完整结论。「{EXCERPT}」[1] 这是第二条完整结论「{EXCERPT}」[1]。")

    assert not result.unsupported
    assert result.sourced == ("这是第一条完整结论。[1]", "这是第二条完整结论[1]。")
    assert result.synthesis == ()
    assert len(result.sourced) + len(result.synthesis) == 2
    assert result.omitted == 0
    assert result.text == "这是第一条完整结论。[1]\n这是第二条完整结论[1]。"


def test_mixed_layers_preserve_text_and_keep_failed_attempts_on_their_own_sentences():
    result = check(
        f"整理甲：[1]数值  10.5。这是第一条原文依据。「{EXCERPT}」[1]"
        f"这是第二条整理内容！[15]这是第二条原文依据「{EXCERPT}」[1]。"
    )

    assert not result.unsupported
    assert result.sourced == ("这是第一条原文依据。[1]", "这是第二条原文依据[1]。")
    assert result.synthesis == ("整理甲：数值  10.5。", "这是第二条整理内容！")
    assert result.text == "整理甲：数值  10.5。\n这是第一条原文依据。[1]\n这是第二条整理内容！\n这是第二条原文依据[1]。"
    assert result.omitted == len(result.synthesis) == 2
    assert result.out_of_range == 1
    assert [sentence.dropped for sentence in result.sentences] == [(1,), (), (15,), ()]


@pytest.mark.parametrize("sources", [SOURCES, None], ids=["verbatim", "legacy"])
def test_all_unsourced_statements_are_still_returned(sources):
    result = check("第一句也有内容.[15]第二句也有内容。", sources)

    assert not result.unsupported
    assert result.sourced == ()
    assert result.synthesis == ("第一句也有内容.", "第二句也有内容。")
    assert result.omitted == len(result.synthesis) == 2
    assert result.text == "第一句也有内容.\n第二句也有内容。"
    assert (result.cited, result.out_of_range) == (0, 1)


@pytest.mark.parametrize("sources", [SOURCES, None], ids=["verbatim", "legacy"])
def test_explicit_missing_coverage_is_still_an_abstention(sources):
    result = check("教材未覆盖这方面内容。", sources)

    assert result.unsupported
    assert result.text == "" and result.cited == 0
    assert result.omitted == len(result.synthesis)
    assert result.sourced == result.synthesis == ()
    assert result.omitted == 0


@pytest.mark.parametrize(
    "text, sources",
    [("[1]\n[15]", SOURCES), ("[1]\n[15]", None), (f"「{EXCERPT}」[1]", SOURCES)],
)
def test_reference_only_fragments_never_enter_either_layer(text, sources):
    result = check(text, sources)

    assert result.unsupported
    assert result.sourced == result.synthesis == ()
    assert result.omitted == result.cited == 0
    assert result.text == ""


def test_legacy_and_verbatim_share_disposition_for_equivalent_evidence():
    legacy = check("第一句话有教材依据。[1] 第二句没有证据。[15]", None)
    verbatim = check(f"第一句话有教材依据。「{EXCERPT}」[1] 第二句没有证据。[15]")

    assert legacy.sourced == verbatim.sourced == ("第一句话有教材依据。[1]",)
    assert legacy.synthesis == verbatim.synthesis == ("第二句没有证据。",)
    assert legacy.text == verbatim.text == "第一句话有教材依据。[1]\n第二句没有证据。"
    assert legacy.omitted == verbatim.omitted == 1


def test_each_path_uses_its_own_evidence_criterion():
    legacy = check("引用编号[1]出现在句中。参照《教材》中的解释[1]。这个编号在有效范围内[1]。", None)
    verbatim = check(f"参考《教材》时，「{EXCERPT}」[1]仍有实质文字。")

    assert legacy.sourced == ("这个编号在有效范围内[1]。",)
    assert legacy.synthesis == ("引用编号出现在句中。", "参照《教材》中的解释。")
    assert verbatim.sourced == ("参考《教材》时，[1]仍有实质文字。",)
    assert verbatim.synthesis == ()


@pytest.mark.parametrize(
    "sourced_count, synthesis_count, expected",
    [(0, 0, 0.0), (0, 2, 0.0), (2, 0, 1.0), (1, 2, 0.3333)],
)
def test_verifiable_coverage_uses_all_substantive_sentences(sourced_count, synthesis_count, expected):
    assert verifiable_coverage(sourced_count, synthesis_count) == expected
