"""
Step 2 单元测试：独立 RAG 三阶段评测、重排适配器（LLM / 专用 Rerank）、
91 条金标集完整性、长文档工具及第 2 期白皮书可视化大屏。
"""
from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import httpx
import pytest

from evaluation.longdoc import (
    chunk_text_baseline_500,
    generate_longdoc_suite_draft,
    load_long_documents_from_dir,
)
from evaluation.rag_evaluator import (
    RAGCase,
    compute_ranking_metrics,
    kb_explicit_doc_hash,
    load_rag_suite,
    match_doc_target,
)
from evaluation.rerankers import DedicatedReranker, LLMReranker


# ── 1. 文档匹配与检索指标计算 ─────────────────────────────────────────────────

def test_match_doc_target_handles_raw_id_hashed_id_title_and_keywords():
    case = RAGCase(
        case_id="T_HASH",
        query="什么是延迟性肌肉酸痛？",
        expected_doc_ids=["delayed-soreness-concept"],
        expected_titles=["什么是延迟性肌肉酸痛"],
        expected_chunk_keywords=["延迟性肌肉酸痛", "一至三天"],
        min_keyword_hits=2,
        topic="training",
    )
    hashed = kb_explicit_doc_hash("delayed-soreness-concept")

    # 原始 ID + 全部关键词命中
    doc_ok = {
        "document_id": hashed,
        "title": "什么是延迟性肌肉酸痛",
        "content": "延迟性肌肉酸痛常在训练后一至三天出现。",
        "topic": "training",
    }
    assert match_doc_target(doc_ok, case) == "doc:delayed-soreness-concept"

    # 仅命中 1 个关键词，不满足 min_keyword_hits=2
    doc_partial_kw = {
        "document_id": hashed,
        "title": "什么是延迟性肌肉酸痛",
        "content": "这里只提到了延迟性肌肉酸痛但没说出现时间。",
        "topic": "training",
    }
    assert match_doc_target(doc_partial_kw, case) is None


def test_compute_ranking_metrics_dedupes_multi_chunk_and_handles_negatives():
    case = RAGCase(
        case_id="M_MULTI",
        query="碳水和蛋白质的作用",
        expected_doc_ids=["doc_a", "doc_b"],
        expected_titles=["碳水", "蛋白质"],
        topic="nutrition",
    )
    # 同一文档 doc_a 出现两个切片，不应让 Recall 或 NDCG 超过正确上限
    docs = [
        {"document_id": "doc_a", "title": "碳水", "content": "chunk0", "topic": "nutrition"},
        {"document_id": "doc_a", "title": "碳水", "content": "chunk1", "topic": "nutrition"},
        {"document_id": "doc_x", "title": "无关", "content": "x", "topic": "training"},
        {"document_id": "doc_b", "title": "蛋白质", "content": "chunk0", "topic": "nutrition"},
    ]
    m = compute_ranking_metrics(docs, case, top_k=5)
    assert m["hit_at_1"] == 1.0
    assert m["hit_at_3"] == 1.0
    assert m["recall_at_k"] == 1.0
    assert m["mrr"] == 1.0
    assert 0.0 < m["ndcg_at_k"] < 1.0  # doc_b 排在第 4 位，故严格小于 1.0
    assert m["topic_isolation"] == 0.75

    # 负样本测试：Jev noul < 0.2 时判为成功拦截
    neg_case = RAGCase(case_id="NEG", query="术后康复", is_negative=True)
    m_neg_ok = compute_ranking_metrics(
        [{"document_id": "doc_a", "score": 0.45, "jev_noul": 0.08}],
        neg_case,
        top_k=5,
    )
    assert m_neg_ok["negative_rejected"] is True
    m_neg_fp = compute_ranking_metrics(
        [{"document_id": "doc_a", "score": 0.88, "jev_noul": 0.72}],
        neg_case,
        top_k=5,
    )
    assert m_neg_fp["negative_rejected"] is False


# ── 2. 重排适配器（LLM / 专用 Rerank）─────────────────────────────────────────

class _FakeAnthropicMessages:
    def __init__(self, text: str, stop_reason: str = "end_turn"):
        self.text = text
        self.stop_reason = stop_reason
        self.last_prompt = ""

    async def create(self, **kwargs):
        self.last_prompt = kwargs["messages"][0]["content"]
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self.text)],
            stop_reason=self.stop_reason,
            usage=SimpleNamespace(input_tokens=320, output_tokens=24),
        )


@pytest.mark.asyncio
async def test_llm_reranker_reorders_and_preserves_200_char_limit():
    fake_msgs = _FakeAnthropicMessages("[2, 0]")
    fake_client = SimpleNamespace(messages=fake_msgs)
    reranker = LLMReranker(client=fake_client, model="mock-llm", preview_char_limit=200)

    candidates = [
        {"document_id": "d0", "title": "候选0", "content": "A" * 400},
        {"document_id": "d1", "title": "候选1", "content": "B" * 400},
        {"document_id": "d2", "title": "候选2", "content": "C" * 400},
    ]
    res = await reranker.rerank("测试查询", candidates, top_k=3)
    assert res.reranked is True
    # 遗漏的索引 1 应自动补齐到末尾
    assert res.order == [2, 0, 1]
    assert [d["document_id"] for d in res.docs] == ["d2", "d0", "d1"]
    assert res.input_tokens == 320 and res.output_tokens == 24
    # 验证 200 字截断仍保留（Before 基线）
    assert "A" * 250 not in fake_msgs.last_prompt


@pytest.mark.asyncio
async def test_dedicated_reranker_reorders_and_retries_429():
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        assert request.url.path.endswith("/rerank")
        assert request.headers["Authorization"] == "Bearer test-sf-key"
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "BAAI/bge-reranker-v2-m3"
        if calls["count"] == 1:
            return httpx.Response(429, json={"error": "rate_limit"})
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.94},
                    {"index": 2, "relevance_score": 0.61},
                    {"index": 0, "relevance_score": 0.12},
                ],
                "meta": {"tokens": {"input_tokens": 180, "output_tokens": 0}},
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        rr = DedicatedReranker(
            base_url="https://api.siliconflow.cn/v1",
            api_key="test-sf-key",
            model="BAAI/bge-reranker-v2-m3",
            http_client=client,
        )
        candidates = [
            {"document_id": "d0", "title": "弱相关", "content": "噪音"},
            {"document_id": "d1", "title": "最相关", "content": "核心答案"},
            {"document_id": "d2", "title": "次相关", "content": "补充"},
        ]
        res = await rr.rerank("核心问题", candidates, top_k=2)

    assert calls["count"] == 2
    assert res.reranked is True
    assert res.order == [1, 2]
    assert [d["document_id"] for d in res.docs] == ["d1", "d2"]
    assert res.docs[0]["rerank_score"] == pytest.approx(0.94)
    assert res.input_tokens == 180
    assert res.estimated_cost_usd == 0.0


# ── 3. 91 条精审金标集完整性与长文档工具测试 ──────────────────────────────────

def test_gold_suite_91_cases_covers_all_27_docs():
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    kb_docs = json.loads((repo_root / "knowledge" / "fitness_knowledge.json").read_text(encoding="utf-8"))["documents"]
    kb_map = {d["document_id"]: d["title"] for d in kb_docs}

    suite_name, _, cases = load_rag_suite(repo_root / "data" / "eval" / "suites" / "rag_retrieval_v1.json")
    assert suite_name == "rag_retrieval_v1"
    assert len(cases) == 91
    assert len({c.case_id for c in cases}) == 91

    pos_cases = [c for c in cases if not c.is_negative]
    neg_cases = [c for c in cases if c.is_negative]
    assert len(pos_cases) == 81
    assert len(neg_cases) == 10

    covered = set()
    for c in pos_cases:
        assert c.expected_doc_ids, f"{c.case_id} 缺少 expected_doc_ids"
        for did, title in zip(c.expected_doc_ids, c.expected_titles):
            assert did in kb_map, f"未知 document_id: {did}"
            assert kb_map[did] == title, f"{did} 标题不一致: {title} != {kb_map[did]}"
            covered.add(did)

    assert covered == set(kb_map.keys())


def test_longdoc_chunking_loading_and_suite_draft(tmp_path: pathlib.Path):
    md_text = "\n".join(
        f"## 第{i}章 抗阻训练原理{i}\n" + ("这是深蹲与硬拉的动作模式与渐进超负荷细节说明。" * 15)
        for i in range(1, 15)
    )
    (tmp_path / "strength_book.md").write_text(md_text, encoding="utf-8")

    docs = load_long_documents_from_dir(tmp_path)
    assert len(docs) == 1
    assert docs[0]["document_id"] == "strength_book"

    chunks = chunk_text_baseline_500(docs[0]["content"], chunk_size=500)
    assert len(chunks) >= 5
    assert all(len(ch) <= 500 for ch in chunks)

    draft = generate_longdoc_suite_draft(docs, target_cases=10, suite_name="rag_longdoc_v1")
    assert len(draft["cases"]) == 10
    assert all(c["expected_doc_ids"] == ["strength_book"] for c in draft["cases"])
    assert all(c["expected_chunk_keywords"] for c in draft["cases"])
