import pytest

from bench.citation_eval import review_hash, score
from core.citations import ABSTAIN_TEXT


def test_citation_metrics_count_occurrences_and_keep_separate_denominators():
    suite = {"cases": [
        {"case_id": "A", "type": "confusable", "expected_doc_ids": ["parent"],
         "expected_heading_paths": ["正确章节"]},
        {"case_id": "B", "type": "supported", "expected_doc_ids": ["other"]},
        {"case_id": "N", "type": "unsupported", "expected_doc_ids": []},
    ]}
    answer = {"response": "第一条。[1] 第二条。[1]", "status": "success", "abstained": False,
              "sources": [{"index": 1, "parent_id": "parent", "heading_path": "错误章节"}]}
    refusal = {"response": ABSTAIN_TEXT, "status": "abstained", "abstained": True, "sources": []}
    captured = {"cases": [{"case_id": key, "response": value}
                          for key, value in {"A": answer, "B": refusal, "N": refusal}.items()]}
    reviews = {"cases": {
        "A": {"response_sha256": review_hash(answer), "supports_claim": [True, False]},
        **{key: {"response_sha256": review_hash(refusal), "supports_claim": []} for key in ("B", "N")},
    }}
    result = score(suite, captured, reviews)
    assert result["citation_accuracy"] == (1, 2)
    assert result["correct_abstention_rate"] == (1, 1)
    assert result["false_abstention_rate"] == (1, 2)
    assert result["case_pass"] == {"A": False, "B": False, "N": True}
    answer["response"] = "改过的内容。[1]"
    with pytest.raises(ValueError, match="changed since source review"):
        score(suite, captured, reviews)


def test_uncertain_citations_preserve_positions_without_entering_the_denominator():
    suite = {"cases": [{"case_id": "A", "type": "supported", "expected_doc_ids": ["parent"]}]}
    answer = {
        "response": "第一条。[1] 第二条。[2]", "status": "success", "abstained": False,
        "sources": [{"index": 1, "parent_id": "parent"}, {"index": 2, "parent_id": "parent"}],
    }
    captured = {"cases": [{"case_id": "A", "response": answer}]}
    review = {"response_sha256": review_hash(answer), "supports_claim": [True, "uncertain"]}
    result = score(suite, captured, {"cases": {"A": review}})
    assert result["citation_accuracy"] == (1, 1)
    assert result["uncertain_citations"] == 1
    assert result["case_pass"] == {"A": None}

    for invalid in ([True], [True, None], [True, 0]):
        review["supports_claim"] = invalid
        with pytest.raises(ValueError, match="one boolean or uncertain label"):
            score(suite, captured, {"cases": {"A": review}})


def test_trace_metrics_ignores_v1_spans_without_verbatim_fields():
    from bench.citation_eval import trace_metrics

    captured = {"cases": [{"trace": [
        {"kind": "citation_validation", "attributes": {"cited": 4}},
        {"kind": "evidence_gate", "attributes": {"context_utilization": .9}},
    ]}, {"trace": [
        {"kind": "citation_validation", "attributes": {
            "verbatim_passed": 1, "verbatim_total": 2, "context_utilization": .25,
        }},
        {"kind": "citation_validation", "attributes": {
            "verbatim_passed": 0, "verbatim_total": 3, "context_utilization": 0.0,
        }},
    ]}, {"trace_http_status": 403}]}
    passed, total, utilization, refused = trace_metrics(captured)
    assert (passed, total, utilization) == (1, 5, [.25, 0.0])
    assert refused == 0


@pytest.mark.asyncio
async def test_capture_fetches_only_the_requested_trace_and_keeps_citation_spans():
    import httpx
    from bench.citation_eval import capture_suite

    def handler(request):
        if request.method == "POST":
            assert request.url.path == "/chat"
            return httpx.Response(200, json={"request_id": "specific-id"})
        assert request.url.path == "/trace/full"
        assert request.url.params["request_id"] == "specific-id"
        return httpx.Response(200, json={"trace": {"spans": [
            {"kind": "intent", "attributes": {}},
            {"kind": "citation_validation", "attributes": {
                "verbatim_passed": 1, "verbatim_total": 1, "context_utilization": .5,
            }},
            {"kind": "llm_call", "name": "llm_call:training#1", "output_tokens": 1200,
             "input_tokens": 980, "attributes": {
                 "stop_reason": "max_tokens", "max_tokens": 1200, "output_text": "internal text",
             }},
            {"kind": "composer", "name": "response_composer", "attributes": {"llm_called": False}},
            {"kind": "composer", "name": "response_composer", "output_tokens": 360,
             "attributes": {"llm_called": True, "stop_reason": "end_turn"}},
        ]}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test") as client:
        captured = await capture_suite(
            client, {"cases": [{"case_id": "A", "query": "测试"}]}, fetch_trace=True
        )
    trace, call, composer = captured["cases"][0]["trace"]
    assert trace["kind"] == "citation_validation"
    assert trace["attributes"]["verbatim_passed"] == 1
    assert call == {"name": "llm_call:training#1", "kind": "llm_call", "stop_reason": "max_tokens",
                    "output_tokens": 1200}
    assert composer == {"name": "response_composer", "kind": "composer", "stop_reason": "end_turn",
                        "output_tokens": 360}


@pytest.mark.asyncio
async def test_capture_keeps_server_errors_and_continues_to_the_next_case():
    import httpx
    from bench.citation_eval import capture_suite

    requests = iter([
        (503, {"request_id": "failed-id", "status": "failed"}),
        (504, {"detail": "timeout"}),
        (200, {"request_id": "success-id", "status": "success"}),
    ])
    traced_ids = []

    def handler(request):
        if request.method == "POST":
            status, body = next(requests)
            return httpx.Response(status, json=body)
        traced_ids.append(request.url.params["request_id"])
        return httpx.Response(200, json={"trace": {"spans": []}})

    suite = {"cases": [{"case_id": key, "query": "测试"} for key in "ABC"]}
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test") as client:
        captured = await capture_suite(client, suite, fetch_trace=True)

    assert [row["http_status"] for row in captured["cases"]] == [503, 504, 200]
    assert captured["cases"][1]["response"] == {"detail": "timeout"}
    assert traced_ids == ["failed-id", "success-id"]


def test_context_utilization_excludes_refusals_only_from_its_own_denominator(capsys):
    from bench.citation_eval import print_trace_metrics

    captured = {"cases": [
        {"trace": [{"kind": "citation_validation", "attributes": {
            "verbatim_passed": 2, "verbatim_total": 3, "context_utilization": .6, "unsupported": False,
        }}]},
        {"trace": [{"kind": "citation_validation", "attributes": {
            "verbatim_passed": 1, "verbatim_total": 2, "context_utilization": 0.0, "unsupported": True,
        }}]},
        {"trace": [{"kind": "citation_validation", "attributes": {"context_utilization": 0.0}}]},
    ]}

    print_trace_metrics(captured)
    assert capsys.readouterr().out.splitlines() == [
        "逐字通过率 3/5 = 60.00%",
        "上下文利用率均值 0.3000（2 个有效样本，1 个拒答样本已排除）",
    ]


def test_capture_metrics_exclude_http_failures_and_keep_refusal_denominators_separate(capsys):
    from bench.citation_eval import print_capture_metrics

    types = {"A": "supported", "B": "confusable", "C": "supported",
             "N": "unsupported", "X": "unsupported", "Y": "unsupported"}
    suite = {"cases": [{"case_id": key, "type": value} for key, value in types.items()]}
    refusal = {"abstained": True, "status": "abstained", "sources": [], "response": ABSTAIN_TEXT}
    partial_refusal = {**refusal, "status": "partial"}
    answer = {"abstained": False, "status": "success"}
    valid_span = {"kind": "citation_validation", "attributes": {
        "verbatim_passed": 2, "verbatim_total": 3, "context_utilization": .6,
    }}
    failure_span = {"kind": "citation_validation", "attributes": {
        "verbatim_passed": 9, "verbatim_total": 10, "context_utilization": 1.0,
    }}
    captured = {"cases": [
        {"case_id": "A", "http_status": 200, "response": answer, "trace": [valid_span]},
        {"case_id": "B", "http_status": 200, "response": refusal},
        {"case_id": "C", "http_status": 503, "response": {}, "trace": [failure_span]},
        {"case_id": "N", "http_status": 200, "response": refusal},
        {"case_id": "X", "http_status": 200, "response": partial_refusal},
        {"case_id": "Y", "http_status": 504, "response": {}, "trace": [failure_span]},
    ]}

    print_capture_metrics(suite, captured)
    assert capsys.readouterr().out.splitlines() == [
        "逐字通过率 2/3 = 66.67%",
        "上下文利用率均值 0.6000（1 个有效样本，0 个拒答样本已排除）",
        "正确拒答 1/2 = 50.00%",
        "假拒答 1/2 = 50.00%（B）",
        "请求失败 2 条：C（http 503）, Y（http 504）",
    ]


def test_coverage_and_utilization_exclude_refusals_and_http_failures(capsys):
    from bench.citation_eval import coverage_metrics, print_trace_metrics

    def row(http_status, *, abstained, coverage, utilization=None):
        trace = [] if utilization is None else [
            {"kind": "citation_validation", "attributes": {"context_utilization": utilization}},
        ]
        return {
            "http_status": http_status,
            "response": {"abstained": abstained, "verifiable_coverage": coverage},
            "trace": trace,
        }

    captured = {"cases": [
        row(200, abstained=False, coverage=.8, utilization=.6),
        row(200, abstained=False, coverage=0.0),
        row(200, abstained=True, coverage=0.0, utilization=.9),
        row(200, abstained=True, coverage=0.0),
        row(503, abstained=False, coverage=1.0, utilization=1.0),
        row(504, abstained=True, coverage=1.0, utilization=1.0),
    ]}

    assert coverage_metrics(captured) == ([.8, 0.0], [.8, 0.0, 0.0, 0.0], 2)
    print_trace_metrics(captured)
    assert capsys.readouterr().out.splitlines() == [
        "逐字通过率 0/0 = 未定义",
        "上下文利用率均值 0.6000（1 个有效样本，1 个拒答样本已排除）",
        "可核查覆盖率均值 0.4000（2 条非拒答样本，2 条拒答已排除）",
        "可核查覆盖率均值 0.2000（含拒答，4 条 HTTP 200 样本）",
    ]
