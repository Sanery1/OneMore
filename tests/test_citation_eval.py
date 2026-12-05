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
    assert trace_metrics(captured) == (1, 5, [.25, 0.0])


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
        ]}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test") as client:
        captured = await capture_suite(
            client, {"cases": [{"case_id": "A", "query": "测试"}]}, fetch_trace=True
        )
    trace, = captured["cases"][0]["trace"]
    assert trace["kind"] == "citation_validation"
    assert trace["attributes"]["verbatim_passed"] == 1
