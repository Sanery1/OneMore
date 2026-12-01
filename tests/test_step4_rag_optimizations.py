"""
Step 4 单元测试：
  - EmbeddingProvider（BGE-M3 1024 维归一化、批处理、重试、缓存、Collection 维度隔离）
  - 可插拔分片器（baseline_500 / sliding_window / heading_aware / parent_child + Small-to-Big 回填）
  - 三视角异构 Query 改写（原始 / 术语化 / HyDE / Step-Back）
  - MCPToolManager 线上 BGE-Reranker 切换、Laya/LLM 兜底与 800 字预览修复
  - Step 4 Before vs After 白皮书大屏渲染与 XSS 转义
"""
from __future__ import annotations

import json
import pathlib
import sys
import threading
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

try:
    import chromadb  # noqa: F401
except ModuleNotFoundError:
    sys.modules["chromadb"] = types.ModuleType("chromadb")

from core.embeddings import (
    ChromaEmbeddingAdapter,
    EmbeddingProvider,
    collection_name_for_embedding,
)
from evaluation.ablation_dashboard import (
    export_ablation_dashboard_html,
    render_ablation_dashboard_html,
)
from evaluation.rerankers import RerankResult
from evaluation.step4_experiments import _compute_saved_cases
from evaluation.rag_evaluator import RAGCase
from tooling.chunking import (
    build_chunking_strategy,
    expand_parent_chunks,
)
from tooling.knowledge_base import KnowledgeBase
from tooling.query_rewrite import execute_query_rewrite, parse_rewrite_output
from tooling.tool_manager import MCPToolManager


# ── 1. EmbeddingProvider 与维度隔离 ───────────────────────────────────────────

def test_collection_name_strictly_isolated_by_model_and_dimension():
    assert (
        collection_name_for_embedding(
            "fitness_knowledge_v1", provider="local", model="all-MiniLM-L6-v2", dimension=384
        )
        == "fitness_knowledge_v1"
    )
    assert (
        collection_name_for_embedding(
            "fitness_knowledge_v1", provider="siliconflow", model="BAAI/bge-m3", dimension=1024
        )
        == "fitness_knowledge_bge_m3_v2"
    )
    assert (
        collection_name_for_embedding(
            "rag_eval_longdoc_v1", provider="siliconflow", model="BAAI/bge-m3", dimension=1024
        )
        == "rag_eval_longdoc_bge_m3_v2"
    )


def test_embedding_provider_batches_normalizes_retries_and_caches():
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        assert request.url.path.endswith("/embeddings")
        assert request.headers["Authorization"] == "Bearer test-emb-key"
        body = json.loads(request.content.decode("utf-8"))
        if calls["count"] == 1:
            return httpx.Response(429, json={"error": "rate_limit"})
        inputs = body["input"]
        pos_map = {"深蹲": 0, "硬拉": 1, "卧推": 2}
        # 故意逆序返回 index 验证严格还原
        data = [
            {"index": i, "embedding": [3.0 if j == pos_map[inputs[i]] else 0.0 for j in range(4)]}
            for i in reversed(range(len(inputs)))
        ]
        return httpx.Response(200, json={"data": data, "usage": {"total_tokens": 40}})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        provider = EmbeddingProvider(
            provider="siliconflow",
            api_key="test-emb-key",
            model="BAAI/bge-m3",
            dimension=4,
            batch_size=2,
            cache_size=16,
            http_client=client,
        )
        vecs = provider.embed_texts(["深蹲", "硬拉", "卧推"])
        assert len(vecs) == 3
        # 3/3 -> 归一化为 1.0
        assert vecs[0] == pytest.approx([1.0, 0.0, 0.0, 0.0])
        assert vecs[1] == pytest.approx([0.0, 1.0, 0.0, 0.0])
        assert vecs[2] == pytest.approx([0.0, 0.0, 1.0, 0.0])
        calls_after_first = calls["count"]

        # 命中缓存不再打网络
        cached = provider.embed_texts(["深蹲", "卧推"])
        assert cached == [vecs[0], vecs[2]]
        assert calls["count"] == calls_after_first

        adapter = ChromaEmbeddingAdapter(provider)
        assert adapter.default_space() == "cosine"
        assert adapter.is_legacy() is False
        with pytest.raises(ValueError):
            adapter.validate_config_update({"dimension": 1024}, {"dimension": 384})


# ── 2. 四种可插拔分片策略与父子回填 ───────────────────────────────────────────

def test_all_four_chunking_strategies_and_parent_child_expansion():
    sample_doc = (
        "# 基础肌动学\n\n"
        "## 第3章 骨骼肌\n\n"
        "### 向心收缩与离心收缩\n"
        + ("肌肉产生作用力并被拉长控制下降速度称为离心收缩，杠铃下放时肱二头肌在做离心收缩。" * 12)
        + "\n<table><tr><td>类型</td><td>长度变化</td></tr><tr><td>向心</td><td>缩短</td></tr></table>\n"
    )

    c_base = build_chunking_strategy("baseline_500").chunk(sample_doc, title="基础肌动学")
    assert len(c_base) >= 2
    assert all(len(c.content) <= 500 for c in c_base)

    c_slide = build_chunking_strategy("sliding_window", chunk_size=300, overlap=80).chunk(sample_doc, title="基础肌动学")
    assert len(c_slide) >= 2
    # 检查表格未在中间被生硬拆碎（应完整保留于某一片段中）
    assert any("<table>" in c.content and "</table>" in c.content for c in c_slide)

    c_head = build_chunking_strategy("heading_aware", chunk_size=320, overlap=60).chunk(sample_doc, title="基础肌动学")
    assert c_head
    assert all("【章节】" in c.content for c in c_head)
    assert any("向心收缩与离心收缩" in c.heading_path for c in c_head)

    c_pc = build_chunking_strategy(
        "parent_child",
        parent_chunk_size=650,
        parent_overlap=80,
        child_chunk_size=200,
        child_overlap=40,
    ).chunk(sample_doc, title="基础肌动学", document_id="kin_book")
    assert len(c_pc) >= 2
    assert all(c.parent_id.startswith("kin_book:p") for c in c_pc)
    assert all(len(c.parent_content) >= len(c.content) for c in c_pc)

    # 模拟同一父块命中两个子块：按 parent_id 去重保留最高分，并回填完整 parent_content
    raw_hits = [
        {"title": "基础肌动学", "content": c_pc[0].content, "score": 0.71, "parent_id": c_pc[0].parent_id, "parent_content": c_pc[0].parent_content},
        {"title": "基础肌动学", "content": c_pc[1].content, "score": 0.89, "parent_id": c_pc[0].parent_id, "parent_content": c_pc[0].parent_content},
    ]
    expanded = expand_parent_chunks(raw_hits, top_k=5)
    assert len(expanded) == 1
    assert expanded[0]["score"] == 0.89
    assert expanded[0]["content"] == c_pc[0].parent_content
    assert "parent_content" not in expanded[0]


def test_knowledge_base_query_falls_back_to_isolated_local_collection():
    class _FakeCol:
        def __init__(self, rows):
            self.rows = rows

        def count(self):
            return len(self.rows)

        def query(self, **kwargs):
            return {
                "documents": [[r["content"] for r in self.rows]],
                "metadatas": [[{"title": r["title"], "document_id": r["id"], "chunk_index": 0} for r in self.rows]],
                "distances": [[0.2 for _ in self.rows]],
            }

    class _FailingRemoteCol:
        def count(self):
            return 1

        def query(self, **kwargs):
            raise RuntimeError("SiliconFlow 503")

    kb = KnowledgeBase.__new__(KnowledgeBase)
    kb._write_lock = threading.RLock()
    kb._embedding_provider = EmbeddingProvider(provider="auto", api_key="dummy-key")
    kb._chunking = build_chunking_strategy("baseline_500")
    kb._collection_name = "fitness_knowledge_bge_m3_v2"
    kb._fallback_collection_name = "fitness_knowledge_v1"
    kb._collection = _FailingRemoteCol()
    kb._fallback_collection = _FakeCol([{"id": "d1", "title": "兜底卡片", "content": "本地 384 维兜底结果"}])

    res = kb.search("深蹲", top_k=3)
    assert len(res) == 1
    assert res[0]["title"] == "兜底卡片"


# ── 3. 三视角异构 Query 改写与线上重排切换 ────────────────────────────────────

def test_parse_heterogeneous_rewrite_output():
    raw = """```json
    {
      "terminology": "延迟性肌肉酸痛 DOMS delayed onset muscle soreness",
      "hyde": "延迟性肌肉酸痛通常在离心训练后24至72小时出现，与肌纤维微损伤相关。",
      "step_back": "抗阻训练后的肌肉恢复与适应机制"
    }
    ```"""
    sub_queries, perspectives = parse_rewrite_output(raw, original_query="练完腿第二天好酸", strategy="heterogeneous")
    assert len(sub_queries) == 4
    assert sub_queries[0] == "练完腿第二天好酸"
    assert set(perspectives.keys()) == {"original", "terminology", "hyde", "step_back"}


@pytest.mark.asyncio
async def test_execute_query_rewrite_falls_back_on_error():
    bad_client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=RuntimeError("timeout"))))
    res = await execute_query_rewrite("肌酸怎么吃", strategy="heterogeneous", anthropic_client=bad_client)
    assert res.sub_queries == ["肌酸怎么吃"]
    assert res.fallback_to_original is True


@pytest.mark.asyncio
async def test_tool_manager_uses_dedicated_reranker_and_falls_back_to_laya(monkeypatch):
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sf-test")
    mgr = MCPToolManager(api_key="test", rerank_provider="rerank", rerank_fallback="laya")

    class _OkDedicated:
        async def rerank(self, query, items, top_k=5):
            return RerankResult(
                reranker_name="rerank",
                model="BAAI/bge-reranker-v2-m3",
                docs=[items[1], items[0]][:top_k],
                order=[1, 0],
                reranked=True,
                latency_ms=12.0,
            )

    mgr._dedicated_reranker = _OkDedicated()
    items = [{"title": "A", "content": "1"}, {"title": "B", "content": "2"}, {"title": "C", "content": "3"}]
    out, reranked = await mgr._rerank_with_status("query", items, top_k=2)
    assert reranked is True
    assert [d["title"] for d in out] == ["B", "A"]

    # 模拟专用 Rerank 挂掉后自动降级到本地 Laya
    class _FailDedicated:
        async def rerank(self, query, items, top_k=5):
            return RerankResult(
                reranker_name="rerank",
                model="BAAI/bge-reranker-v2-m3",
                docs=items[:top_k],
                order=[0, 1],
                reranked=False,
                latency_ms=5.0,
                error="503",
            )

    class _OkLaya:
        async def rerank(self, query, items, top_k=5):
            return RerankResult(
                reranker_name="laya",
                model="convaiinnovations/laya:multilingual",
                docs=[items[2], items[0]][:top_k],
                order=[2, 0],
                reranked=True,
                latency_ms=8.0,
            )

    mgr._dedicated_reranker = _FailDedicated()
    mgr._laya_reranker = _OkLaya()
    out2, reranked2 = await mgr._rerank_with_status("query", items, top_k=2)
    assert reranked2 is True
    assert [d["title"] for d in out2] == ["C", "A"]


# ── 4. Step 4 救回错题对比与第 4 期白皮书大屏渲染 ─────────────────────────────

def test_saved_cases_and_ablation_dashboard_html(tmp_path: pathlib.Path):
    cases = [
        RAGCase(case_id="C1", query="DOMS 是什么", expected_doc_ids=["d1"], expected_titles=["延迟性酸痛"]),
    ]
    before = {
        "C1": {
            "metrics": {"hit_at_1": 0.0, "hit_at_3": 0.0, "hit_at_5": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0},
            "top_docs": [{"title": "无关卡片", "snippet": "噪音"}],
        }
    }
    after = {
        "C1": {
            "metrics": {"hit_at_1": 1.0, "hit_at_3": 1.0, "hit_at_5": 1.0, "mrr": 1.0, "ndcg_at_k": 1.0},
            "top_docs": [{"title": "延迟性酸痛", "snippet": "训练后1-3天酸痛"}],
        }
    }
    saved = _compute_saved_cases(
        cases,
        before,
        after,
        perspectives_map={"C1": {"original": "DOMS 是什么", "terminology": "延迟性肌肉酸痛"}},
        stage_label="端到端",
    )
    assert len(saved) == 1
    assert saved[0]["case_id"] == "C1"

    report = {
        "schema_version": "step4_ablation_v1",
        "generated_at": "2026-12-01T00:00:00Z",
        "elapsed_s": 1.2,
        "dataset_order": ["short"],
        "datasets": {
            "short": {
                "dataset": "short",
                "suite_name": "rag_retrieval_v1",
                "total_cases": 1,
                "positive_cases": 1,
                "negative_cases": 0,
                "top_k": 5,
                "elapsed_s": 1.2,
                "strategies": [
                    {
                        "key": "A_baseline",
                        "code": "A",
                        "name": "基线 A",
                        "group": "baseline",
                        "description": "</script><script>alert(1)</script>",
                        "metrics": {"hit_at_1": 0.3, "hit_at_3": 0.5, "hit_at_5": 0.7, "recall_all": 0.7, "mrr": 0.4, "ndcg_at_k": 0.45, "latency_p95_ms": 900, "total_cost_usd": 0.02},
                    },
                    {
                        "key": "E_bge_rerank",
                        "code": "E★",
                        "name": "终版 BGE-Rerank",
                        "group": "rerank",
                        "description": "优化闭环",
                        "metrics": {"hit_at_1": 0.9, "hit_at_3": 0.95, "hit_at_5": 0.95, "recall_all": 0.95, "mrr": 0.92, "ndcg_at_k": 0.93, "latency_p95_ms": 420, "total_cost_usd": 0.0},
                    },
                ],
                "attribution": {
                    "best_chunking_strategy": "heading_aware",
                    "embedding_gain_vs_minilm": {"hit_at_1": 0.2, "hit_at_3": 0.2, "ndcg_at_k": 0.2},
                    "chunking_gain_vs_baseline500": {"hit_at_1": 0.1, "hit_at_3": 0.1, "ndcg_at_k": 0.1},
                    "rewrite_gain_vs_legacy": {"recall_all": 0.1, "hit_at_5": 0.1, "mrr": 0.1},
                    "end_to_end_gain_before_vs_after": {"hit_at_1": 0.6, "hit_at_3": 0.45, "ndcg_at_k": 0.48, "latency_p95_delta_ms": -480},
                },
                "saved_cases": {"overall_before_vs_after": saved},
            }
        },
    }
    html_out = tmp_path / "ablation.html"
    export_ablation_dashboard_html(report, html_out)
    text = html_out.read_text(encoding="utf-8")
    assert "__INITIAL_REPORT__" not in text
    assert "<\\/script>" in text
    assert "EchoMind" in text
    assert "EchoMind" in render_ablation_dashboard_html(None, mode="online")
