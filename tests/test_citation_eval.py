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
