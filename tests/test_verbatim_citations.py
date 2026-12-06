import pytest

from core.citations import Citation, RetrievedSource, check_citations, normalize_for_match

FULL = "肌肉在保持恒定长度的情况下产生主动力"
SECOND = "外部力矩大于内部力矩时肌肉主动承受拉长"


def source(excerpt):
    return RetrievedSource("测试教材", "章节", "块", 0.8, excerpt)


def validate(text, *excerpts, source_count=None):
    return check_citations(
        text, len(excerpts) if source_count is None else source_count,
        require_evidence=True, sources=[source(excerpt) for excerpt in excerpts],
    )


@pytest.mark.parametrize(("quote", "excerpt"), [
    (FULL, "本节定义：" + FULL + "，此时没有关节运动。"),
    ("肌肉在保持 恒定长度的情况下\n产生主动力", FULL),
    ("ＡＴＰ（供能），肌肉主动产生张力！", "ATP(供能), 肌肉主动产生张力."),
])
def test_verbatim_quote_preserves_model_text_but_never_renders_it(quote, excerpt):
    result = validate(f"肌肉收缩时会产生力量。教材原文：「{quote}」[1]", excerpt)
    assert result.text == "肌肉收缩时会产生力量。[1]"
    assert (result.verbatim_passed, result.verbatim_total) == (1, 1)
    assert result.verbatim_failed == ()
    assert (result.cited, result.out_of_range, result.omitted) == (1, 0, 0)
    assert "「" not in result.text and "」" not in result.text and quote not in result.text
    sentence, = result.sentences
    assert sentence.verified
    assert sentence.citations == (Citation(1, quote, True),)
    assert sentence.dropped == ()


@pytest.mark.parametrize("quote", [
    "肌肉在主动用力时仍旧维持原有长度",
    FULL[:8],
    "肌 肉 在 保 持 恒 定 长 …",
    "",
])
def test_rewritten_short_or_empty_quote_is_dropped(quote):
    result = validate(f"这是模型声称的事实。「{quote}」[1]", FULL)
    assert not result.unsupported and result.text == "这是模型声称的事实。"
    assert result.synthesis == ("这是模型声称的事实。",)
    assert (result.verbatim_passed, result.verbatim_total, result.out_of_range) == (0, 1, 0)
    sentence, = result.sentences
    assert sentence.text == "这是模型声称的事实。"
    assert not sentence.verified and sentence.citations == ()
    assert sentence.dropped == (1,)


def test_failed_verbatim_samples_keep_only_the_first_three_and_truncate_quotes():
    rewritten = "肌肉在主动用力时仍旧维持原有长度。" * 5
    result = validate(
        f"第一句话使用改写的引文。「{rewritten}」[1]\n第二句话使用空引文。「」[1]\n"
        "第三句话没有提供引文。[2]\n第四句话只有引用编号。[3]",
        FULL, SECOND, FULL,
    )

    assert result.verbatim_total == 4
    assert result.verbatim_failed == (f"[1] {rewritten[:60]}", "[1] <无引文>", "[2] <无引文>")


@pytest.mark.parametrize(("quote", "verified"), [
    ("股四头肌与臀大肌协同发力", True),
    ("四头肌与臀大肌协同发力", False),
])
def test_verbatim_minimum_has_an_exact_twelve_character_boundary(quote, verified):
    source_text = "股四头肌与臀大肌协同发力"
    result = validate(f"这是一条完整的结论。「{quote}」[1]", source_text)
    assert result.sentences[0].verified is verified


def test_sources_length_controls_range_and_preserves_the_other_sentence():
    result = validate(f"第一句话有教材依据。「{FULL}」[1]\n第二句话没有有效出处。「{FULL}」[4]", FULL, source_count=7)
    assert result.verbatim_total == 2 and result.verbatim_passed == 1
    assert result.out_of_range == 1
    assert result.sentences[0].dropped == ()
    assert result.sentences[1].dropped == (4,)
    assert "[1]" in result.text and "[4]" not in result.text and "第二句" in result.text
    assert result.synthesis == ("第二句话没有有效出处。",)


def test_two_quotes_on_a_sentence_are_independent():
    result = validate(f"分别定义了两种收缩。「{FULL}」[1]「{SECOND}」[2]", FULL, SECOND)
    sentence, = result.sentences
    assert [citation.index for citation in sentence.citations] == [1, 2]
    assert sentence.dropped == () and sentence.verified
    assert (result.verbatim_passed, result.verbatim_total) == (2, 2)


def test_one_of_two_quotes_can_fail_without_losing_the_sentence():
    result = validate(f"混合引用的结论。「{FULL}」[1]「{FULL}」[2]", FULL, SECOND)
    sentence, = result.sentences
    assert sentence.verified and sentence.citations == (Citation(1, FULL, True),)
    assert sentence.dropped == (2,)
    assert result.text == "混合引用的结论。[1]"
    assert (result.verbatim_passed, result.verbatim_total) == (1, 2)


@pytest.mark.parametrize("suffix", [
    "[1]",
    f"「{FULL}」「{FULL}」[1]",
    f"「前缀「{FULL}」[1]",
])
def test_bare_marker_and_ambiguous_adjacent_quotes_are_dropped(suffix):
    result = validate("这是一条完整的结论。" + suffix, FULL)
    assert not result.unsupported
    assert result.text == "这是一条完整的结论。" and result.synthesis == ("这是一条完整的结论。",)
    assert result.sentences[0].dropped == (1,)
    assert result.verbatim_total == 1


def test_quote_punctuation_and_source_footnotes_do_not_create_sentences_or_attempts():
    quote = "肌肉主动产生主动力。\n[88]长度仍保持不变。"
    result = validate(f"这是一个完整的结论。「{quote}」[1]", quote)
    assert len(result.sentences) == 1
    assert result.sentences[0].citations == (Citation(1, quote, True),)
    assert result.verbatim_total == 1 and result.out_of_range == 0
    assert "88" not in result.text


def test_normalization_uses_only_the_specified_punctuation_and_whitespace():
    assert normalize_for_match(" Ａ\tＢ\nｃ\u3000—……「x」[y] ‘z’ / + _ ") == "ABcxyz/+_"


@pytest.mark.parametrize(("text", "count", "require_evidence", "expected"), [
    ("第一句话有教材依据。[1] 第二句没有出处。[15]", 1, True,
     ("第一句话有教材依据。[1]\n第二句没有出处。", 1, 1, False, 1)),
    ("教材没有提到该动作。相邻动作可用其他练法[1]。", 1, True,
     ("教材没有提到该动作。\n相邻动作可用其他练法[1]。", 1, 0, False, 1)),
    (" 这一完整结论带有编号。[1] [8] ", 1, False, ("这一完整结论带有编号。[1]", 1, 1, False, 0)),
    ("「这是一个普通句子」[1]。", 1, True, ("「这是一个普通句子」[1]。", 1, 0, False, 0)),
])
def test_none_and_omitted_sources_match_legacy_results(text, count, require_evidence, expected):
    for kwargs in ({}, {"sources": None}):
        result = check_citations(text, count, require_evidence=require_evidence, **kwargs)
        assert (result.text, result.cited, result.out_of_range, result.unsupported, result.omitted) == expected
        assert (result.sentences, result.verbatim_passed, result.verbatim_total) == ((), 0, 0)


def test_preserves_unpaired_corner_quotes_in_visible_text():
    text = "「深蹲」和「硬拉」都是复合动作。"
    result = check_citations(text, 1, require_evidence=False, sources=[source(FULL)])
    assert result.text == text
    assert result.verbatim_total == 0


def test_preserves_unpaired_corner_quotes_alongside_verified_quote():
    statement = "「深蹲」和「硬拉」都是复合动作。"
    quote = "肌肉产生主动力时，肌肉长度保持恒定"
    result = validate(f"{statement}教材原文：「{quote}」[1]", quote)
    assert result.text == f"{statement}[1]"
    sentence, = result.sentences
    assert sentence.citations == (Citation(1, quote, True),)


@pytest.mark.parametrize("markup", [
    "教材原文：{quote} [1]",
    "原文：{quote}[1]",
    "原文摘录：{quote}[1]",
    "“{quote}”[1]",
])
def test_additional_quote_formats_use_the_same_verbatim_check(markup):
    result = validate("这是一条完整的结论。" + markup.format(quote=FULL), FULL)

    assert result.text == "这是一条完整的结论。[1]"
    sentence, = result.sentences
    assert sentence.citations == (Citation(1, FULL, True),)
    assert (result.verbatim_passed, result.verbatim_total) == (1, 1)


@pytest.mark.parametrize("markup", ["教材原文：{quote}", "“{quote}”"])
@pytest.mark.parametrize("length", [200, 201])
def test_additional_quote_formats_bound_the_text_to_200_characters(markup, length):
    quote = "这" * length
    marked_quote = markup.format(quote=quote)
    result = validate(f"前一条完整的结论。{marked_quote}[1]。后一条完整的结论。", quote)

    assert result.verbatim_total == 1
    if length == 200:
        assert result.verbatim_passed == 1
        assert result.text == "前一条完整的结论。[1]\n后一条完整的结论。"
    else:
        assert result.verbatim_passed == 0
        visible = marked_quote.removeprefix("教材原文：")
        assert result.synthesis == ("前一条完整的结论。", f"{visible}。", "后一条完整的结论。")


@pytest.mark.parametrize("separator", ["。", "。\n", "\n", ". "])
def test_unnumbered_quote_label_is_hidden_without_claiming_the_next_reference(separator):
    result = validate(f"教材原文：{FULL}{separator}下一句是独立的结论[1]。", FULL)

    assert result.synthesis == (FULL + separator.rstrip(), "下一句是独立的结论。")
    assert result.verbatim_passed == 0
    assert result.verbatim_failed == ("[1] <无引文>",)
    assert result.text == f"{FULL}{separator.rstrip()}\n下一句是独立的结论。"


def test_ordinary_colon_is_not_a_quote_label():
    result = validate(f"具体表现：{FULL}[1]。", FULL)

    assert result.synthesis == (f"具体表现：{FULL}。",)
    assert (result.verbatim_passed, result.verbatim_total) == (0, 1)


def test_labeled_quote_keeps_verbatim_minimum_and_rejects_rewritten_text():
    result = validate(
        f"第一句话有完整的表述。原文：{FULL[:8]}[1]。第二句话也有完整的表述。原文摘录：{SECOND}[1]", FULL,
    )

    assert result.synthesis == ("第一句话有完整的表述。", "第二句话也有完整的表述。")
    assert (result.verbatim_passed, result.verbatim_total) == (0, 2)
    assert result.verbatim_failed == (f"[1] {FULL[:8]}", f"[1] {SECOND}")
