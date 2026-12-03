"""
Step 4 单元测试：
  - EmbeddingProvider（BGE-M3 1024 维归一化、批处理、重试、缓存、Collection 维度隔离）
  - 可插拔分片器（baseline_500 / sliding_window / heading_aware / parent_child + Small-to-Big 回填）
  - 三视角异构 Query 改写（原始 / 术语化 / HyDE / Step-Back）
  - MCPToolManager 线上 BGE/Qwen3 重排切换、3 级容灾降级链与 800 字预览修复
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
from evaluation.rerankers import (
    CascadeReranker,
    DedicatedReranker,
    LLMReranker,
    QueryAugmentedReranker,
    RerankResult,
)
from evaluation.step4_experiments import _compute_saved_cases
from evaluation.rag_evaluator import (
    RAGCase,
    compute_evidence_coverage,
    compute_ranking_metrics,
    compute_topk_evidence_recall,
    load_rag_suite,
    match_doc_target,
)
from tooling.chunking import (
    build_chunking_strategy,
    expand_parent_chunks,
    fetch_parent_siblings_from_collection,
    stitch_parent_children,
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

        # 清空缓存后重新打网络（消除消融实验跨组延迟偏差）
        provider.clear_cache()
        refetched = provider.embed_texts(["深蹲"])
        assert refetched == [vecs[0]]
        assert calls["count"] > calls_after_first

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
    # Step 4.5 无冗余重构：不再在子块元数据中冗余保存 parent_content
    assert all(c.parent_content == "" for c in c_pc)

    # 验证同一 parent_id 下所有兄弟子块按 (child_index, prefix_len, overlap_chars) 无缝拼接，零重复零缺字
    first_pid = c_pc[0].parent_id
    pid_siblings = [c for c in c_pc if c.parent_id == first_pid]
    assert len(pid_siblings) >= 2
    assert [c.child_index for c in pid_siblings] == list(range(len(pid_siblings)))
    assert pid_siblings[0].overlap_chars == 0
    stitched = stitch_parent_children([
        {
            "content": c.content,
            "child_index": c.child_index,
            "prefix_len": c.prefix_len,
            "overlap_chars": c.overlap_chars,
        }
        for c in reversed(pid_siblings)  # 故意乱序输入验证按 child_index 严格还原
    ])
    assert stitched.startswith("【章节】")
    assert len(stitched) > len(pid_siblings[0].content)
    # 章节前缀只出现一次（无重复拼接）
    assert stitched.count("【章节】") == 1
    # 最后一个子块结尾文字完整保留（无缺字）
    tail_body = pid_siblings[-1].content[pid_siblings[-1].prefix_len :]
    assert stitched.endswith(tail_body)

    # 模拟通过 Chroma collection.get(where={"parent_id": ...}) 批量捞回兄弟块拼接
    class _FakeSiblingCol:
        def get(self, where=None, include=None):
            target_pids = set()
            if isinstance(where, dict) and "parent_id" in where:
                val = where["parent_id"]
                if isinstance(val, dict) and "$in" in val:
                    target_pids.update(val["$in"])
                else:
                    target_pids.add(val)
            docs, metas = [], []
            for c in c_pc:
                if c.parent_id in target_pids:
                    docs.append(c.content)
                    metas.append({
                        "parent_id": c.parent_id,
                        "child_index": c.child_index,
                        "prefix_len": c.prefix_len,
                        "overlap_chars": c.overlap_chars,
                    })
            return {"documents": docs, "metadatas": metas}

    fake_col = _FakeSiblingCol()
    raw_hits = [
        {"title": "基础肌动学", "content": pid_siblings[0].content, "score": 0.71, "parent_id": first_pid, "child_index": 0, "prefix_len": pid_siblings[0].prefix_len, "overlap_chars": 0},
        {"title": "基础肌动学", "content": pid_siblings[1].content, "score": 0.89, "parent_id": first_pid, "child_index": 1, "prefix_len": pid_siblings[1].prefix_len, "overlap_chars": pid_siblings[1].overlap_chars},
    ]
    expanded = expand_parent_chunks(
        raw_hits,
        top_k=5,
        sibling_fetcher=lambda pids: fetch_parent_siblings_from_collection(fake_col, pids),
    )
    assert len(expanded) == 1
    assert expanded[0]["score"] == 0.89
    assert expanded[0]["content"] == stitched
    assert "parent_content" not in expanded[0]
    assert "overlap_chars" not in expanded[0]

    # 兼容旧版携带 parent_content 的集合记录
    legacy_expanded = expand_parent_chunks([
        {"title": "旧版", "content": "子块", "score": 0.8, "parent_id": "old:p0", "parent_content": "完整旧版父段"}
    ])
    assert legacy_expanded[0]["content"] == "完整旧版父段"
    assert "parent_content" not in legacy_expanded[0]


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
async def test_tool_manager_uses_dedicated_reranker_and_falls_back_to_raw_vector(monkeypatch):
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sf-test")
    mgr = MCPToolManager(api_key="test", rerank_provider="rerank", rerank_fallback="none")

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

    # 模拟专用 Rerank 挂掉且未启用后续降级时退回裸向量前 top_k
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

    mgr._dedicated_reranker = _FailDedicated()
    out2, reranked2 = await mgr._rerank_with_status("query", items, top_k=2)
    assert reranked2 is False
    assert [d["title"] for d in out2] == ["A", "B"]


@pytest.mark.asyncio
async def test_tool_manager_level1_exception_falls_back_to_level2_dedicated(monkeypatch):
    """验证 3 级容灾降级链：第 1 级 Qwen3 抛异常时能自动落到第 2 级 BGE 并返回重排结果。"""
    monkeypatch.setenv("QWEN_RERANK_API_KEY", "bce-v3-test")
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sf-test")
    mgr = MCPToolManager(api_key="test", rerank_provider="auto", rerank_fallback="auto")

    seen = {}

    class _ExplodingQwen:
        async def rerank(self, query, items, top_k=5):
            seen["qwen_query"] = query
            raise RuntimeError("qianfan 504 gateway timeout")

    class _OkDedicated:
        async def rerank(self, query, items, top_k=5):
            seen["bge_query"] = query
            return RerankResult(
                reranker_name="rerank",
                model="BAAI/bge-reranker-v2-m3",
                docs=[items[2], items[1]][:top_k],
                order=[2, 1],
                reranked=True,
                latency_ms=9.0,
            )

    mgr._qwen_reranker = _ExplodingQwen()
    mgr._dedicated_reranker = _OkDedicated()
    items = [{"title": "A", "content": "1"}, {"title": "B", "content": "2"}, {"title": "C", "content": "3"}]
    out, reranked = await mgr._rerank_with_status(
        "后面背骨像小翅膀翘起来",
        items,
        top_k=2,
        terminology_query="翼状肩胛",
    )
    assert reranked is True
    assert [d["title"] for d in out] == ["C", "B"]
    assert "翼状肩胛" in seen["qwen_query"]
    assert seen["bge_query"] == "后面背骨像小翅膀翘起来"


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


@pytest.mark.asyncio
async def test_llm_reranker_disables_thinking_by_default():
    captured_kwargs = {}

    async def _fake_create(**kwargs):
        captured_kwargs.update(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="[1, 0]")],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=50, output_tokens=8),
        )

    fake_client = SimpleNamespace(messages=SimpleNamespace(create=_fake_create))
    rr = LLMReranker(client=fake_client, model="deepseek-flash", preview_char_limit=800, structured_format=True)
    assert rr.enable_thinking is False

    res = await rr.rerank(
        "深蹲膝盖痛",
        [{"title": "A", "content": "内容A"}, {"title": "B", "content": "内容B"}],
        top_k=2,
    )
    assert res.reranked is True
    assert res.order == [1, 0]
    assert captured_kwargs.get("extra_body", {}).get("thinking") == {"type": "disabled"}


def test_step4_5_lite_and_hard_suites_load_cleanly():
    root = pathlib.Path(__file__).resolve().parents[1]
    lite_name, _, lite_cases = load_rag_suite(root / "data/eval/suites/rag_retrieval_lite_v1.json")
    assert lite_name == "rag_retrieval_lite_v1"
    assert 30 <= len(lite_cases) <= 40
    lite_docs = {d for c in lite_cases for d in c.expected_doc_ids}
    assert len(lite_docs) == 27  # 仍 100% 覆盖全部 27 张短卡片
    assert sum(1 for c in lite_cases if c.is_negative) >= 5

    hard_name, _, hard_cases = load_rag_suite(root / "data/eval/suites/rag_longdoc_hard_v1.json")
    assert hard_name == "rag_longdoc_hard_v1"
    assert 20 <= len(hard_cases) <= 30
    pos_hard = [c for c in hard_cases if not c.is_negative]
    neg_hard = [c for c in hard_cases if c.is_negative]
    assert len(pos_hard) >= 20
    assert len(neg_hard) >= 3
    assert all(c.expected_evidence and c.min_evidence_coverage >= 0.5 for c in pos_hard)


def test_evidence_span_coverage_detects_truncation_and_is_chunk_id_agnostic():
    ev = [
        "完整的髌骨为股四头肌创造了一个2英寸的内部力臂。",
        "在没有髌骨的情况下，股四头肌的内部力臂减少到1.5英寸，伸膝力矩减少到了375磅·英寸。",
    ]
    case = RAGCase(
        case_id="EV_1",
        query="髌骨拿掉后劲儿掉多少",
        expected_doc_ids=["基础肌动学"],
        expected_titles=["基础肌动学"],
        expected_evidence=ev,
        min_evidence_coverage=0.6,
    )
    # 完整片段（即便换行/标点与原句略有差异）应得到 1.0 覆盖率并命中
    full_doc = {
        "title": "基础肌动学",
        "document_id": "基础肌动学",
        "content": "完整的髌骨为股四头肌创造了一个2英寸的内部力臂\n在没有髌骨的情况下，股四头肌的内部力臂减少到1.5英寸，伸膝力矩减少到了375磅·英寸。",
    }
    assert compute_evidence_coverage(full_doc["content"], ev) == 1.0
    assert match_doc_target(full_doc, case) is not None

    # 硬切截断只保留前半句（< 60% 覆盖）应如实判未完整命中，防止切碎蹭分
    half_doc = {
        "title": "基础肌动学",
        "document_id": "基础肌动学",
        "content": "完整的髌骨为股四头肌创造了一个2英寸的内部力臂。",
    }
    cov_half = compute_evidence_coverage(half_doc["content"], ev)
    assert 0.3 < cov_half < 0.55
    assert match_doc_target(half_doc, case) is None

    # Top-K 两块拼齐前后半句时，Top-K 并集覆盖率应为 1.0
    other_half = {
        "title": "基础肌动学",
        "document_id": "基础肌动学",
        "content": "在没有髌骨的情况下，股四头肌的内部力臂减少到1.5英寸，伸膝力矩减少到了375磅·英寸。",
    }
    assert compute_topk_evidence_recall([half_doc, other_half], ev) == 1.0
    m = compute_ranking_metrics([half_doc, full_doc], case, top_k=2)
    assert m["hit_at_1"] == 0.0
    assert m["hit_at_3"] == 1.0
    assert m["evidence_recall_at_k"] == 1.0
    assert m["top1_evidence_coverage"] == cov_half


@pytest.mark.asyncio
async def test_query_augmented_reranker_fuses_original_and_terminology_scores():
    class _FakeCalibrated:
        name = "bge"
        model = "BAAI/bge-reranker-v2-m3"

        async def rerank(self, query, candidates, top_k=5):
            # 原始口语对“翼状肩胛”打分偏低(0.30)，但注入专业术语后打分飙升(0.95)
            is_aug = "翼状肩胛" in query
            scores = {0: 0.45, 1: 0.95 if is_aug else 0.30}
            ordered = sorted(scores.keys(), key=lambda i: -scores[i])[:top_k]
            docs = [{**candidates[i], "rerank_score": scores[i], "rerank_rank": r + 1} for r, i in enumerate(ordered)]
            return RerankResult(
                reranker_name=self.name,
                model=self.model,
                docs=docs,
                order=ordered,
                reranked=True,
                latency_ms=10.0,
                extra={"scores_by_idx": {str(k): v for k, v in scores.items()}},
            )

        async def aclose(self):
            pass

    dual = QueryAugmentedReranker(
        _FakeCalibrated(),
        query_augment_fn=lambda q: "翼状肩胛 前锯肌无力" if "小翅膀" in q else "",
        orig_weight=0.40,
    )
    cands = [{"title": "干扰项", "content": "普通俯卧撑"}, {"title": "目标项", "content": "翼状肩胛与前锯肌"}]
    res = await dual.rerank("做俯卧撑后面背骨像小翅膀翘起来", cands, top_k=2)
    assert res.reranked is True
    assert res.order[0] == 1  # 融合后目标项 0.4*0.30 + 0.6*0.95 = 0.69 > 0.45，成功翻盘登顶
    assert res.docs[0]["title"] == "目标项"
    assert res.extra["dual_used"] is True


@pytest.mark.asyncio
async def test_cascade_reranker_three_confidence_gates():
    strong_calls = {"count": 0}

    class _FakeFast:
        name = "fast"
        model = "bge"

        def __init__(self, scores):
            self._scores = scores

        async def rerank(self, query, candidates, top_k=5):
            ordered = sorted(range(len(candidates)), key=lambda i: -self._scores[i])[:top_k]
            docs = [{**candidates[i], "rerank_score": self._scores[i]} for i in ordered]
            return RerankResult(
                reranker_name="fast",
                model="bge",
                docs=docs,
                order=ordered,
                reranked=True,
                latency_ms=5.0,
            )

        async def aclose(self):
            pass

    class _FakeStrong:
        name = "strong"
        model = "qwen3-8b"

        async def rerank(self, query, candidates, top_k=5):
            strong_calls["count"] += 1
            ordered = list(reversed(range(len(candidates))))[:top_k]
            docs = [{**candidates[i], "rerank_score": 0.99 - r * 0.1} for r, i in enumerate(ordered)]
            return RerankResult(
                reranker_name="strong",
                model="qwen3-8b",
                docs=docs,
                order=ordered,
                reranked=True,
                latency_ms=50.0,
            )

        async def aclose(self):
            pass

    cands = [{"title": "A", "content": "a"}, {"title": "B", "content": "b"}]
    # Gate 1: 低分直接拒答，不触发强模型
    c1 = CascadeReranker(_FakeFast([0.12, 0.05]), _FakeStrong(), reject_threshold=0.25, accept_threshold=0.80)
    r1 = await c1.rerank("无覆盖负样本", cands, top_k=2)
    assert r1.extra["cascade_decision"] == "reject_low_score"
    assert strong_calls["count"] == 0

    # Gate 2: 高分且分差充足，快速放行不触发强模型
    c2 = CascadeReranker(_FakeFast([0.92, 0.40]), _FakeStrong(), reject_threshold=0.25, accept_threshold=0.80, margin_threshold=0.12)
    r2 = await c2.rerank("常规明确问题", cands, top_k=2)
    assert r2.extra["cascade_decision"] == "fast_accept"
    assert r2.order == [0, 1]
    assert strong_calls["count"] == 0

    # Gate 3: 中间灰区 / 分数胶着，升级强模型终审
    c3 = CascadeReranker(_FakeFast([0.62, 0.58]), _FakeStrong(), reject_threshold=0.25, accept_threshold=0.80, margin_threshold=0.12)
    r3 = await c3.rerank("口语隐喻难题", cands, top_k=2)
    assert r3.extra["cascade_decision"] == "escalated"
    assert r3.order == [1, 0]
    assert strong_calls["count"] == 1


@pytest.mark.asyncio
async def test_tool_manager_qwen_single_call_terminology_and_failover_chain(monkeypatch):
    monkeypatch.setenv("QWEN_RERANK_API_KEY", "bce-v3-test")
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sf-test")
    mgr = MCPToolManager(api_key="test", rerank_provider="auto", rerank_fallback="auto")

    seen_queries = {}

    class _OkQwen:
        async def rerank(self, query, items, top_k=5):
            seen_queries["qwen"] = query
            return RerankResult(
                reranker_name="qwen_rerank",
                model="qwen3-reranker-8b",
                docs=[items[2], items[0]][:top_k],
                order=[2, 0],
                reranked=True,
                latency_ms=20.0,
            )

    mgr._qwen_reranker = _OkQwen()
    items = [{"title": "A", "content": "1"}, {"title": "B", "content": "2"}, {"title": "C", "content": "3"}]
    out, reranked = await mgr._rerank_with_status(
        "后面背骨像小翅膀翘起来",
        items,
        top_k=2,
        terminology_query="翼状肩胛 前锯肌无力",
    )
    assert reranked is True
    assert [d["title"] for d in out] == ["C", "A"]
    assert "翼状肩胛 前锯肌无力" in seen_queries["qwen"]

    # 模拟千帆挂掉 → 自动降级到免费 BGE-Reranker，且 BGE 收到的是纯原始 query（不含术语拼接）
    class _FailQwen:
        async def rerank(self, query, items, top_k=5):
            return RerankResult(
                reranker_name="qwen_rerank",
                model="qwen3-reranker-8b",
                docs=items[:top_k],
                order=[0, 1],
                reranked=False,
                latency_ms=5.0,
                error="ConnectError",
            )

    class _OkBge:
        async def rerank(self, query, items, top_k=5):
            seen_queries["bge"] = query
            return RerankResult(
                reranker_name="rerank",
                model="BAAI/bge-reranker-v2-m3",
                docs=[items[1], items[0]][:top_k],
                order=[1, 0],
                reranked=True,
                latency_ms=8.0,
            )

    mgr._qwen_reranker = _FailQwen()
    mgr._dedicated_reranker = _OkBge()
    out2, reranked2 = await mgr._rerank_with_status(
        "后面背骨像小翅膀翘起来",
        items,
        top_k=2,
        terminology_query="翼状肩胛 前锯肌无力",
    )
    assert reranked2 is True
    assert [d["title"] for d in out2] == ["B", "A"]
    assert seen_queries["bge"] == "后面背骨像小翅膀翘起来"




