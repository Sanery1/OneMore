"""
Step 4 RAG 系统优化 Before/After 自动化消融实验运行器（实验 A / G / B / C / D / F / E）。

支持在「27 条短卡片（91 题）」与「50 万字训练/营养长文档（50 题）」双测试集上，
按严格可控变量法逐项量化以下优化收益并生成结构化对比报告：
  - A (Baseline)       : all-MiniLM-L6-v2 + 固定 500 字硬切 + 同质改写 + LLM[:200]
  - G (Embedding 重构) : all-MiniLM-L6-v2 -> BAAI/bge-m3 (1024 维) 裸向量净增益
  - B (重叠滑窗分片)   : 句边界切分 + 100 字滑动重叠
  - C (标题感知分块)   : Markdown / 中文章节层级路径注入每个切片头部
  - D (父子分块)       : Small-to-Big（260 字子块检索 -> 1000 字完整父段落回填）
  - F (三视角异构改写) : 原 Query + 术语化 + HyDE + Step-Back vs 旧同质改写
  - E (重排修复+落地)  : LLM[:200] vs LLM[:800] vs BAAI/bge-reranker-v2-m3 vs Laya
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import pathlib
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from core.embeddings import EmbeddingProvider, collection_name_for_embedding
from evaluation.longdoc import LongDocKnowledgeBase, load_long_documents_from_dir
from evaluation.rag_evaluator import (
    RAGCase,
    _aggregate_stage_metrics,
    _compact_doc_preview,
    _dedupe_docs,
    compute_ranking_metrics,
    load_rag_suite,
)
from evaluation.rerankers import (
    BaseReranker,
    CascadeReranker,
    DedicatedReranker,
    LLMReranker,
    LayaReranker,
    QueryAugmentedReranker,
    build_qwen_reranker_from_env,
)
from tooling.chunking import PARENT_CHILD_SCHEMA_VERSION, build_chunking_strategy
from tooling.knowledge_base import KnowledgeBase
from tooling.query_rewrite import execute_query_rewrite

logger = logging.getLogger(__name__)

STRATEGY_META: Dict[str, Dict[str, str]] = {
    "A_baseline": {
        "code": "A",
        "name": "基线方案 A（MiniLM + 500硬切 + 同质改写 + LLM[:200]）",
        "group": "baseline",
        "description": "Step 2 原始基线：384 维纯英文小模型 + 固定 500 字句号硬切 + 同质改写 + LLM 200 字截断重排",
    },
    "A_raw": {
        "code": "A0",
        "name": "基线裸向量（MiniLM + 500硬切）",
        "group": "embedding",
        "description": "384 维 all-MiniLM-L6-v2 + 固定 500 字硬切直接检索（无改写、无重排）",
    },
    "G_bge_m3_raw": {
        "code": "G",
        "name": "实验 G · BGE-M3 裸向量（1024维 + 500硬切）",
        "group": "embedding",
        "description": "统一 Embedding 为免费 BAAI/bge-m3（1024 维 cosine），量化纯向量语义升级净增益",
    },
    "B_sliding_raw": {
        "code": "B",
        "name": "实验 B · 重叠滑窗裸向量（BGE-M3 + 100字重叠）",
        "group": "chunking",
        "description": "句边界切分 + 100 字滑动重叠（Overlap），缓解跨块语义断裂",
    },
    "C_heading_raw": {
        "code": "C",
        "name": "实验 C · 标题感知裸向量（BGE-M3 + 章节路径注入）",
        "group": "chunking",
        "description": "解析章节标题层级树，将完整章节路径注入每个切片头部",
    },
    "D_parent_child_raw": {
        "code": "D",
        "name": "实验 D · 父子分块裸向量（无冗余子块检索 → 兄弟块无缝拼接）",
        "group": "chunking",
        "description": "Small-to-Big 无冗余重构：仅存 260 字子块与 4 个偏移字段（省 ~75% 空间），命中后捞取兄弟块按偏移无缝拼接完整父段落",
    },
    "F_legacy_rewrite": {
        "code": "F0",
        "name": "实验 F 对照 · 旧同质 Query 改写（Stage 2 候选池）",
        "group": "rewrite",
        "description": "在最优分片 + BGE-M3 上使用旧版 3 角度同质改写 + 并行召回",
    },
    "F_hetero_rewrite": {
        "code": "F",
        "name": "实验 F · 三视角异构改写（术语化 + HyDE + Step-Back）",
        "group": "rewrite",
        "description": "在最优分片 + BGE-M3 上使用 4 路异构互补召回（原Query / 术语化 / HyDE / Step-Back）",
    },
    "E_llm_200": {
        "code": "E0",
        "name": "实验 E 对照 · LLM 重排（旧 [:200] 截断）",
        "group": "rerank",
        "description": "新底座（BGE-M3 + 最优分片 + 异构改写）下保留 [:200] 截断作为重排下限对照",
    },
    "E_llm_800": {
        "code": "E1",
        "name": "实验 E · LLM 重排修复（800字结构化正文）",
        "group": "rerank",
        "description": "修复 [:200] 截断、去掉哈希冗余并保留 800 字结构化正文作为 LLM 重排上限",
    },
    "E_bge_rerank": {
        "code": "E★",
        "name": "实验 E · 免费 BAAI/bge-reranker-v2-m3（原句基线）",
        "group": "rerank",
        "description": "原句直连免费 BGE-Reranker 精排（$0 成本，100% 负样本拦截）",
    },
    "E_bge_dual": {
        "code": "E3",
        "name": "实验 E · 免费 BGE-Reranker 双路术语增强（$0 升级）",
        "group": "rerank",
        "description": "复用 Stage 2 专业术语改写与原始 Query 并行打分融合（0.40 原句 + 0.60 术语增强），$0 成本补齐小模型口语短板",
    },
    "E_qwen_rerank": {
        "code": "E4",
        "name": "实验 E · 百度千帆 Qwen3-Reranker-8B（原句精排）",
        "group": "rerank",
        "description": "8B LLM 底座重排模型（百度千帆 /v2/rerank），自带强中文推理能力与 0~1 校准相关性分",
    },
    "E_qwen_dual": {
        "code": "E5",
        "name": "实验 E · 百度千帆 Qwen3-Reranker-8B 双路术语增强",
        "group": "rerank",
        "description": "Qwen3-Reranker-8B + Stage 2 专业术语双路并行打分融合，冲击精排 SOTA 上限",
    },
    "E_cascade_bge_qwen": {
        "code": "E6",
        "name": "实验 E · 置信度门控级联（双路 BGE → 灰区 Qwen3-8B）",
        "group": "rerank",
        "description": "低分(<0.25)直接拒答 + 高置信(>=0.80且分差>=0.12)快速放行 + 仅灰区 Top-8 升级千帆 Qwen3-Reranker-8B 终审",
    },
    "E_cascade_bge_llm": {
        "code": "E7",
        "name": "实验 E · 置信度门控级联（双路 BGE → 灰区 LLM[:800]）",
        "group": "rerank",
        "description": "低分(<0.25)直接拒答守住100%负样本拦截 + 高置信快速放行 + 仅灰区 Top-8 升级 LLM[:800] 终审",
    },
    "E_laya": {
        "code": "E2",
        "name": "实验 E 兜底 · Laya 本地决策模型重排",
        "group": "rerank",
        "description": "完整优化闭环下的离线本地兜底方案：convaiinnovations/laya:multilingual",
    },
}


def _short_docs_from_json() -> List[Dict[str, str]]:
    root = pathlib.Path(__file__).resolve().parents[1]
    path = root / "knowledge" / "fitness_knowledge.json"
    return json.loads(path.read_text(encoding="utf-8"))["documents"]


def _build_short_kb(
    *,
    chroma_dir: pathlib.Path,
    provider: EmbeddingProvider,
    chunking_name: str,
    reset: bool = False,
) -> KnowledgeBase:
    col_base = "ablate_short_v1"
    raw_col = collection_name_for_embedding(
        col_base,
        provider=provider.provider,
        model=provider.model,
        dimension=provider.dimension,
    )
    col_name = raw_col if chunking_name == "baseline_500" else f"{raw_col}_{chunking_name}"
    kb = KnowledgeBase(
        chroma_host="127.0.0.1",
        chroma_port=1,  # 强制直连本地 PersistentClient，避免依赖外部 Chroma 容器
        chroma_path=str(chroma_dir),
        embedding_provider=provider,
        chunking_strategy=chunking_name,
        collection_name=col_name,
    )
    if (
        not reset
        and chunking_name == "parent_child"
        and kb.doc_count > 0
        and (getattr(kb._collection, "metadata", None) or {}).get("parent_child_schema") != PARENT_CHILD_SCHEMA_VERSION
    ):
        logger.info("检测到旧版冗余 parent_child 集合，自动重建为无冗余 %s 架构: %s", PARENT_CHILD_SCHEMA_VERSION, col_name)
        reset = True
    if reset and kb.doc_count > 0:
        kb._client.delete_collection(col_name)
        kb = KnowledgeBase(
            chroma_host="127.0.0.1",
            chroma_port=1,
            chroma_path=str(chroma_dir),
            embedding_provider=provider,
            chunking_strategy=chunking_name,
            collection_name=col_name,
        )
    if kb.doc_count == 0:
        kb.add_documents(_short_docs_from_json())
    return kb


def _build_longdoc_kb(
    *,
    chroma_dir: pathlib.Path,
    long_docs_dir: pathlib.Path,
    provider: EmbeddingProvider,
    chunking_name: str,
    reset: bool = False,
) -> LongDocKnowledgeBase:
    kb = LongDocKnowledgeBase(
        chroma_path=chroma_dir,
        chunking_strategy=chunking_name,
        embedding_provider=provider,
        batch_size=32,
    )
    if (
        not reset
        and chunking_name == "parent_child"
        and kb.doc_count > 0
        and (getattr(kb._collection, "metadata", None) or {}).get("parent_child_schema") != PARENT_CHILD_SCHEMA_VERSION
    ):
        logger.info(
            "检测到旧版冗余长文档 parent_child 集合，自动重建为无冗余 %s 架构: %s",
            PARENT_CHILD_SCHEMA_VERSION,
            kb.collection_name,
        )
        reset = True
    if reset or kb.doc_count == 0:
        if reset:
            kb.reset_collection()
        docs = load_long_documents_from_dir(long_docs_dir)
        kb.add_documents(docs)
    return kb


async def _evaluate_raw_stage(
    search_fn: Callable[[str, int, Optional[str]], Any],
    cases: Sequence[RAGCase],
    *,
    top_k: int = 5,
    recall_k: int = 5,
    concurrency: int = 4,
    progress_label: str = "",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """对给定知识库执行 Stage 1 裸向量评测，返回 (汇总指标, 逐题指标与摘要, 逐题原始命中)。"""
    sem = asyncio.Semaphore(max(1, concurrency))
    per_case: Dict[str, Dict[str, Any]] = {}
    raw_hits: Dict[str, List[Dict[str, Any]]] = {}
    items_for_agg: List[Dict[str, Any]] = [None] * len(cases)  # type: ignore

    async def _one(idx: int, case: RAGCase) -> None:
        async with sem:
            t0 = time.monotonic()
            docs = await search_fn(case.query, recall_k, case.topic)
            latency_ms = round((time.monotonic() - t0) * 1000, 2)
            metrics = compute_ranking_metrics(docs, case, top_k=top_k)
            raw_hits[case.case_id] = list(docs)
            row = {
                "case_id": case.case_id,
                "is_negative": case.is_negative,
                "latency_ms": latency_ms,
                "metrics": metrics,
                "top_docs": [_compact_doc_preview(d) for d in docs[:top_k]],
            }
            per_case[case.case_id] = row
            items_for_agg[idx] = row

    await asyncio.gather(*(_one(i, c) for i, c in enumerate(cases)))
    summary = _aggregate_stage_metrics(
        items_for_agg,
        extractor=lambda c: c["metrics"],
        latency_extractor=lambda c: float(c["latency_ms"]),
    )
    summary["total_cost_usd"] = 0.0
    summary["total_input_tokens"] = 0
    summary["total_output_tokens"] = 0
    if progress_cb is not None and progress_label:
        progress_cb(
            f"[OK] {progress_label}: Hit@1={summary['hit_at_1']*100:.1f}% "
            f"Hit@3={summary['hit_at_3']*100:.1f}% Hit@5={summary['hit_at_5']*100:.1f}% "
            f"MRR={summary['mrr']*100:.1f}% NDCG@{top_k}={summary['ndcg_at_k']*100:.1f}%"
        )
    return summary, per_case, raw_hits


async def _evaluate_rewrite_pool(
    search_fn: Callable[[str, int, Optional[str]], Any],
    cases: Sequence[RAGCase],
    *,
    raw_hits: Dict[str, List[Dict[str, Any]]],
    strategy: str,
    top_k: int = 5,
    recall_k: int = 5,
    concurrency: int = 3,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, str]]]:
    """在 Stage 1 基础上执行指定策略的 Query 改写与并行召回，返回候选池供 Stage 3 共用。"""
    sem = asyncio.Semaphore(max(1, concurrency))
    per_case: Dict[str, Dict[str, Any]] = {}
    pools: Dict[str, List[Dict[str, Any]]] = {}
    perspectives_map: Dict[str, Dict[str, str]] = {}
    items_for_agg: List[Dict[str, Any]] = [None] * len(cases)  # type: ignore
    total_in_tok = 0
    total_out_tok = 0

    async def _one(idx: int, case: RAGCase) -> None:
        nonlocal total_in_tok, total_out_tok
        async with sem:
            t0 = time.monotonic()
            rw_res = await execute_query_rewrite(case.query, strategy=strategy, n=3)
            total_in_tok += rw_res.input_tokens
            total_out_tok += rw_res.output_tokens
            perspectives_map[case.case_id] = dict(rw_res.perspectives)
            extra_queries = [q for q in rw_res.sub_queries if q != case.query]
            extra_lists: List[List[Dict[str, Any]]] = []
            if extra_queries:
                extra_lists = list(
                    await asyncio.gather(*(search_fn(sq, recall_k, case.topic) for sq in extra_queries))
                )
            base_docs = raw_hits.get(case.case_id) or await search_fn(case.query, recall_k, case.topic)
            merged = _dedupe_docs([base_docs, *extra_lists])
            latency_ms = round((time.monotonic() - t0) * 1000, 2)
            metrics = compute_ranking_metrics(merged, case, top_k=top_k)
            pools[case.case_id] = merged
            row = {
                "case_id": case.case_id,
                "is_negative": case.is_negative,
                "latency_ms": latency_ms,
                "sub_queries": rw_res.sub_queries,
                "perspectives": rw_res.perspectives,
                "candidate_count": len(merged),
                "metrics": metrics,
                "top_docs": [_compact_doc_preview(d) for d in merged[:top_k]],
            }
            per_case[case.case_id] = row
            items_for_agg[idx] = row

    await asyncio.gather(*(_one(i, c) for i, c in enumerate(cases)))
    summary = _aggregate_stage_metrics(
        items_for_agg,
        extractor=lambda c: c["metrics"],
        latency_extractor=lambda c: float(c["latency_ms"]),
    )
    summary["total_input_tokens"] = total_in_tok
    summary["total_output_tokens"] = total_out_tok
    summary["total_cost_usd"] = round((total_in_tok * 0.28 + total_out_tok * 0.42) / 1_000_000.0, 6)
    if progress_cb is not None:
        progress_cb(
            f"[OK] Rewrite({strategy}): Recall@All={summary['recall_all']*100:.1f}% "
            f"Hit@5={summary['hit_at_5']*100:.1f}% MRR={summary['mrr']*100:.1f}%"
        )
    return summary, per_case, pools, perspectives_map


async def _evaluate_reranker_on_pool(
    reranker: BaseReranker,
    cases: Sequence[RAGCase],
    pools: Dict[str, List[Dict[str, Any]]],
    *,
    top_k: int = 5,
    concurrency: int = 3,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """在同一批 Stage 2 候选池上运行指定重排器。"""
    sem = asyncio.Semaphore(max(1, concurrency))
    per_case: Dict[str, Dict[str, Any]] = {}
    items_for_agg: List[Dict[str, Any]] = [None] * len(cases)  # type: ignore
    total_in_tok = 0
    total_out_tok = 0
    total_cost = 0.0
    error_count = 0
    cascade_counts: Dict[str, int] = {}

    async def _one(idx: int, case: RAGCase) -> None:
        nonlocal total_in_tok, total_out_tok, total_cost, error_count
        async with sem:
            cands = pools.get(case.case_id) or []
            res = await reranker.rerank(case.query, cands, top_k=top_k)
            metrics = compute_ranking_metrics(res.docs, case, top_k=top_k)
            total_in_tok += res.input_tokens
            total_out_tok += res.output_tokens
            total_cost += res.estimated_cost_usd
            if not res.reranked:
                error_count += 1
            c_dec = (res.extra or {}).get("cascade_decision")
            if isinstance(c_dec, str) and c_dec:
                cascade_counts[c_dec] = cascade_counts.get(c_dec, 0) + 1
            row = {
                "case_id": case.case_id,
                "is_negative": case.is_negative,
                "latency_ms": res.latency_ms,
                "reranked": res.reranked,
                "error": res.error,
                "cascade_decision": c_dec,
                "metrics": metrics,
                "top_docs": [_compact_doc_preview(d) for d in res.docs[:top_k]],
            }
            per_case[case.case_id] = row
            items_for_agg[idx] = row

    await asyncio.gather(*(_one(i, c) for i, c in enumerate(cases)))
    summary = _aggregate_stage_metrics(
        items_for_agg,
        extractor=lambda c: c["metrics"],
        latency_extractor=lambda c: float(c["latency_ms"]),
    )
    summary["model"] = reranker.model
    summary["total_input_tokens"] = total_in_tok
    summary["total_output_tokens"] = total_out_tok
    summary["total_cost_usd"] = round(total_cost, 6)
    summary["error_count"] = error_count
    if cascade_counts:
        esc = cascade_counts.get("escalated", 0)
        summary["cascade_stats"] = {
            **cascade_counts,
            "escalation_rate": round(esc / max(1, len(cases)), 4),
        }
    if progress_cb is not None:
        esc_note = ""
        if cascade_counts:
            esc_note = f" Esc={summary['cascade_stats']['escalation_rate']*100:.0f}%"
        progress_cb(
            f"[OK] Rerank({reranker.name}:{reranker.model}): Hit@1={summary['hit_at_1']*100:.1f}% "
            f"Hit@3={summary['hit_at_3']*100:.1f}% MRR={summary['mrr']*100:.1f}% "
            f"NDCG@{top_k}={summary['ndcg_at_k']*100:.1f}% P95={summary['latency_p95_ms']:.0f}ms{esc_note}"
        )
    return summary, per_case


def _extract_baseline_from_report(
    report_path: pathlib.Path,
    cases: Sequence[RAGCase],
) -> Optional[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Dict[str, Any]]]]:
    """从 Step 2 已落盘基线报告直接提取 A0(裸向量) / A1(旧改写) / A2(LLM[:200])，零重复开销。"""
    if not report_path.exists():
        return None
    raw = json.loads(report_path.read_text(encoding="utf-8"))
    case_ids = {c.case_id for c in cases}
    raw_cases = [c for c in (raw.get("cases") or []) if c.get("case_id") in case_ids]
    if len(raw_cases) != len(cases):
        return None

    s1 = dict(raw["stages"]["stage1_raw"])
    s2 = dict(raw["stages"]["stage2_rewrite"])
    s3_llm = dict((raw["stages"].get("stage3_comparison", {}).get("rerankers") or {}).get("llm") or {})
    if not s3_llm:
        return None

    per_case_a2: Dict[str, Dict[str, Any]] = {}
    per_case_a0: Dict[str, Dict[str, Any]] = {}
    for c in raw_cases:
        cid = c["case_id"]
        per_case_a0[cid] = {
            "case_id": cid,
            "metrics": c["stage1_raw"]["metrics"],
            "top_docs": c["stage1_raw"].get("top_docs") or [],
        }
        llm_row = (c.get("stage3_rerankers") or {}).get("llm") or {}
        per_case_a2[cid] = {
            "case_id": cid,
            "metrics": llm_row.get("metrics") or {},
            "top_docs": llm_row.get("top_docs") or [],
            "sub_queries": c.get("sub_queries") or [],
        }
    return s1, s2, s3_llm, {"A_raw": per_case_a0, "A_baseline": per_case_a2}


def _compute_saved_cases(
    cases: Sequence[RAGCase],
    before_map: Dict[str, Dict[str, Any]],
    after_map: Dict[str, Dict[str, Any]],
    *,
    perspectives_map: Optional[Dict[str, Dict[str, str]]] = None,
    stage_label: str = "",
) -> List[Dict[str, Any]]:
    """对比 Before 与 After，找出 Before 未进 Top-3 或未命中而被 After 救回的典型错题。"""
    saved: List[Dict[str, Any]] = []
    for case in cases:
        if case.is_negative:
            continue
        b = before_map.get(case.case_id)
        a = after_map.get(case.case_id)
        if not b or not a:
            continue
        bm = b.get("metrics") or {}
        am = a.get("metrics") or {}
        b_hit3 = float(bm.get("hit_at_3", 0.0))
        a_hit3 = float(am.get("hit_at_3", 0.0))
        b_hit1 = float(bm.get("hit_at_1", 0.0))
        a_hit1 = float(am.get("hit_at_1", 0.0))
        b_mrr = float(bm.get("mrr", 0.0))
        a_mrr = float(am.get("mrr", 0.0))

        improved_rank = (b_hit3 == 0.0 and a_hit3 > 0.0) or (b_hit1 == 0.0 and a_hit1 > 0.0) or (a_mrr - b_mrr >= 0.25)
        if not improved_rank:
            continue

        saved.append({
            "case_id": case.case_id,
            "query": case.query,
            "topic": case.topic or "auto",
            "query_type": case.query_type,
            "expected_titles": case.expected_titles,
            "expected_chunk_keywords": case.expected_chunk_keywords,
            "stage": stage_label,
            "before_metrics": {
                "hit_at_1": b_hit1,
                "hit_at_3": b_hit3,
                "hit_at_5": float(bm.get("hit_at_5", 0.0)),
                "mrr": b_mrr,
                "ndcg_at_k": float(bm.get("ndcg_at_k", 0.0)),
            },
            "after_metrics": {
                "hit_at_1": a_hit1,
                "hit_at_3": a_hit3,
                "hit_at_5": float(am.get("hit_at_5", 0.0)),
                "mrr": a_mrr,
                "ndcg_at_k": float(am.get("ndcg_at_k", 0.0)),
            },
            "before_top_docs": (b.get("top_docs") or [])[:3],
            "after_top_docs": (a.get("top_docs") or [])[:3],
            "perspectives": (perspectives_map or {}).get(case.case_id) or {},
        })
    return saved


async def run_dataset_ablation(
    dataset_key: str,
    *,
    suite_path: str | pathlib.Path,
    long_docs_dir: str | pathlib.Path = "data/eval/long_docs",
    baseline_report_path: Optional[str | pathlib.Path] = None,
    chroma_base_dir: str | pathlib.Path = "data/chroma_ablation",
    top_k: int = 5,
    recall_k: int = 5,
    limit: int = 0,
    concurrency: int = 3,
    reset_collections: bool = False,
    best_chunking_override: str = "auto",
    include_llm_rerank: bool = True,
    include_laya: bool = False,
    include_sota_rerank: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """在单个数据集（short 或 longdoc）上跑通 Step 4 全量对照实验。"""
    t_start = time.monotonic()
    suite_name, suite_desc, cases = load_rag_suite(suite_path)
    if limit > 0:
        cases = cases[:limit]
    if not cases:
        raise ValueError(f"测试集为空: {suite_path}")

    base_dir = pathlib.Path(chroma_base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    # Step 4.5：禁用跨组 query 向量缓存（cache_size=0），确保 G/B/C/D 四组裸向量 P95 延迟完全公平
    bge_provider = EmbeddingProvider(provider="auto", cache_size=0)
    if not bge_provider.is_remote:
        raise RuntimeError("运行 Step 4 消融实验需要配置 SILICONFLOW_API_KEY / RAG_EMBEDDING_API_KEY 以启用 BAAI/bge-m3")

    is_longdoc = dataset_key.startswith("longdoc")
    kb_namespace = "longdoc" if is_longdoc else "short"

    def _log(msg: str) -> None:
        logger.info(msg)
        if progress_cb is not None:
            progress_cb(msg)

    _log(f"=== 开始 Step 4 消融实验 [{dataset_key}] | 题集={suite_name} ({len(cases)} 题) ===")

    strategies_summary: Dict[str, Dict[str, Any]] = {}
    per_case_maps: Dict[str, Dict[str, Dict[str, Any]]] = {}

    # ── 1. 基线 A（MiniLM + baseline_500 + legacy rewrite + LLM[:200]）──────
    reused_baseline = None
    if baseline_report_path and limit == 0:
        reused_baseline = _extract_baseline_from_report(pathlib.Path(baseline_report_path), cases)

    if reused_baseline is not None:
        a0_sum, a1_sum, a2_sum, a_cases = reused_baseline
        strategies_summary["A_raw"] = a0_sum
        strategies_summary["A_baseline"] = a2_sum
        per_case_maps["A_raw"] = a_cases["A_raw"]
        per_case_maps["A_baseline"] = a_cases["A_baseline"]
        _log(
            f"[复用 Step 2 基线] A_raw Hit@3={a0_sum['hit_at_3']*100:.1f}% | "
            f"A_baseline(LLM[:200]) Hit@1={a2_sum['hit_at_1']*100:.1f}% NDCG@{top_k}={a2_sum['ndcg_at_k']*100:.1f}%"
        )
    else:
        local_provider = EmbeddingProvider(provider="local")
        local_dir = base_dir / f"{kb_namespace}_local"
        if is_longdoc:
            kb_local = _build_longdoc_kb(
                chroma_dir=local_dir,
                long_docs_dir=pathlib.Path(long_docs_dir),
                provider=local_provider,
                chunking_name="baseline_500",
                reset=reset_collections,
            )
        else:
            kb_local = _build_short_kb(
                chroma_dir=local_dir,
                provider=local_provider,
                chunking_name="baseline_500",
                reset=reset_collections,
            )
        a0_sum, a0_cases, a0_hits = await _evaluate_raw_stage(
            kb_local.search_async, cases, top_k=top_k, recall_k=recall_k, concurrency=concurrency,
            progress_label=f"{dataset_key}/A_raw", progress_cb=progress_cb,
        )
        strategies_summary["A_raw"] = a0_sum
        per_case_maps["A_raw"] = a0_cases
        _, _, a_pool, _ = await _evaluate_rewrite_pool(
            kb_local.search_async, cases, raw_hits=a0_hits, strategy="legacy",
            top_k=top_k, recall_k=recall_k, concurrency=concurrency, progress_cb=progress_cb,
        )
        llm200 = LLMReranker(preview_char_limit=200, structured_format=False, enable_thinking=False)
        try:
            a2_sum, a2_cases = await _evaluate_reranker_on_pool(
                llm200, cases, a_pool, top_k=top_k, concurrency=concurrency, progress_cb=progress_cb,
            )
        finally:
            await llm200.aclose()
        strategies_summary["A_baseline"] = a2_sum
        per_case_maps["A_baseline"] = a2_cases

    # ── 2. 实验 G（Embedding 统一重构：BAAI/bge-m3 1024d）+ 实验 B/C/D（四种分片）──
    chunking_configs = [
        ("G_bge_m3_raw", "baseline_500"),
        ("B_sliding_raw", "sliding_window"),
        ("C_heading_raw", "heading_aware"),
        ("D_parent_child_raw", "parent_child"),
    ]
    chunking_kbs: Dict[str, Any] = {}
    chunking_hits: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    for exp_key, chunk_name in chunking_configs:
        col_dir = base_dir / f"{kb_namespace}_bge_m3_{chunk_name}"
        _log(f"正在构建/加载向量集合: {dataset_key} ({kb_namespace}) / {chunk_name} (BAAI/bge-m3 1024d)...")
        if is_longdoc:
            kb_x = _build_longdoc_kb(
                chroma_dir=col_dir,
                long_docs_dir=pathlib.Path(long_docs_dir),
                provider=bge_provider,
                chunking_name=chunk_name,
                reset=reset_collections,
            )
        else:
            kb_x = _build_short_kb(
                chroma_dir=col_dir,
                provider=bge_provider,
                chunking_name=chunk_name,
                reset=reset_collections,
            )
        chunking_kbs[chunk_name] = kb_x
        bge_provider.clear_cache()
        sum_x, cases_x, hits_x = await _evaluate_raw_stage(
            kb_x.search_async, cases, top_k=top_k, recall_k=recall_k, concurrency=concurrency,
            progress_label=f"{dataset_key}/{exp_key}", progress_cb=progress_cb,
        )
        strategies_summary[exp_key] = sum_x
        per_case_maps[exp_key] = cases_x
        chunking_hits[chunk_name] = hits_x

    # 选出 Stage 1 裸向量最优分片策略（按 NDCG*0.45 + MRR*0.35 + Hit@3*0.20）
    if best_chunking_override != "auto" and best_chunking_override in chunking_kbs:
        best_chunking = best_chunking_override
    else:
        def _raw_score(exp_k: str) -> float:
            m = strategies_summary[exp_k]
            return m["ndcg_at_k"] * 0.45 + m["mrr"] * 0.35 + m["hit_at_3"] * 0.20

        best_exp = max([e for e, _ in chunking_configs], key=_raw_score)
        best_chunking = dict(chunking_configs)[best_exp]

    _log(f"[{dataset_key}] 自动选定最优分片策略进入 Stage 2/3 实验: {best_chunking}")
    best_kb = chunking_kbs[best_chunking]
    best_raw_hits = chunking_hits[best_chunking]

    # ── 3. 实验 F（Query 改写对比：legacy 同质 vs heterogeneous 三视角异构）────
    f0_sum, f0_cases, _, _ = await _evaluate_rewrite_pool(
        best_kb.search_async, cases, raw_hits=best_raw_hits, strategy="legacy",
        top_k=top_k, recall_k=recall_k, concurrency=concurrency, progress_cb=progress_cb,
    )
    strategies_summary["F_legacy_rewrite"] = f0_sum
    per_case_maps["F_legacy_rewrite"] = f0_cases

    f1_sum, f1_cases, f1_pool, hetero_perspectives = await _evaluate_rewrite_pool(
        best_kb.search_async, cases, raw_hits=best_raw_hits, strategy="heterogeneous",
        top_k=top_k, recall_k=recall_k, concurrency=concurrency, progress_cb=progress_cb,
    )
    strategies_summary["F_hetero_rewrite"] = f1_sum
    per_case_maps["F_hetero_rewrite"] = f1_cases

    # ── 4. 实验 E（重排对比：LLM[:200] / LLM[:800] / BGE / 双路增强 / 千帆Qwen3-8B / 级联 / Laya）──
    term_by_query: Dict[str, str] = {
        c.query: str((hetero_perspectives.get(c.case_id) or {}).get("terminology") or "").strip()
        for c in cases
    }
    rerankers_to_run: List[Tuple[str, BaseReranker]] = []
    llm_800_rr: Optional[LLMReranker] = None
    if include_llm_rerank and os.getenv("ANTHROPIC_API_KEY", "").strip():
        rerankers_to_run.append(("E_llm_200", LLMReranker(preview_char_limit=200, structured_format=False, enable_thinking=False)))
        llm_800_rr = LLMReranker(preview_char_limit=800, structured_format=True, enable_thinking=False)
        rerankers_to_run.append(("E_llm_800", llm_800_rr))

    bge_rr = DedicatedReranker()
    rerankers_to_run.append(("E_bge_rerank", bge_rr))

    if include_sota_rerank:
        bge_dual_rr = QueryAugmentedReranker(
            bge_rr,
            query_augment_fn=term_by_query.get,
            orig_weight=0.40,
            name="bge_dual",
            owns_inner=False,
        )
        rerankers_to_run.append(("E_bge_dual", bge_dual_rr))

        qwen_rr = build_qwen_reranker_from_env()
        if qwen_rr is not None:
            rerankers_to_run.append(("E_qwen_rerank", qwen_rr))
            qwen_dual_rr = QueryAugmentedReranker(
                qwen_rr,
                query_augment_fn=term_by_query.get,
                orig_weight=0.40,
                name="qwen_dual",
                owns_inner=False,
            )
            rerankers_to_run.append(("E_qwen_dual", qwen_dual_rr))
            rerankers_to_run.append((
                "E_cascade_bge_qwen",
                CascadeReranker(
                    bge_dual_rr,
                    qwen_rr,
                    reject_threshold=0.25,
                    accept_threshold=0.80,
                    margin_threshold=0.12,
                    escalate_top_n=8,
                    name="cascade_bge_qwen",
                    owns_children=False,
                ),
            ))
        if llm_800_rr is not None:
            rerankers_to_run.append((
                "E_cascade_bge_llm",
                CascadeReranker(
                    bge_dual_rr,
                    llm_800_rr,
                    reject_threshold=0.25,
                    accept_threshold=0.80,
                    margin_threshold=0.12,
                    escalate_top_n=8,
                    name="cascade_bge_llm",
                    owns_children=False,
                ),
            ))

    if include_laya:
        rerankers_to_run.append(("E_laya", LayaReranker(backend="local")))

    try:
        for exp_key, rr in rerankers_to_run:
            sum_r, cases_r = await _evaluate_reranker_on_pool(
                rr, cases, f1_pool, top_k=top_k, concurrency=concurrency, progress_cb=progress_cb,
            )
            strategies_summary[exp_key] = sum_r
            per_case_maps[exp_key] = cases_r
    finally:
        for _, rr in rerankers_to_run:
            await rr.aclose()

    bge_provider.close()

    # ── 5. 组装策略卡片、逐项归因增量与“救回错题明细” ────────────────────────
    strategy_rows: List[Dict[str, Any]] = []
    order_keys = [
        "A_raw", "G_bge_m3_raw", "B_sliding_raw", "C_heading_raw", "D_parent_child_raw",
        "F_legacy_rewrite", "F_hetero_rewrite",
        "A_baseline", "E_llm_200", "E_llm_800", "E_bge_rerank",
        "E_bge_dual", "E_qwen_rerank", "E_qwen_dual", "E_cascade_bge_qwen", "E_cascade_bge_llm",
        "E_laya",
    ]
    for key in order_keys:
        if key not in strategies_summary:
            continue
        meta = STRATEGY_META[key]
        m = strategies_summary[key]
        strategy_rows.append({
            "key": key,
            "code": meta["code"],
            "name": meta["name"],
            "group": meta["group"],
            "description": meta["description"],
            "metrics": m,
        })

    # 计算核心阶段增益归因
    raw_before = strategies_summary["A_raw"]
    raw_bge = strategies_summary["G_bge_m3_raw"]
    raw_best_chunk = strategies_summary[
        {"baseline_500": "G_bge_m3_raw", "sliding_window": "B_sliding_raw", "heading_aware": "C_heading_raw", "parent_child": "D_parent_child_raw"}[best_chunking]
    ]
    rw_old = strategies_summary["F_legacy_rewrite"]
    rw_new = strategies_summary["F_hetero_rewrite"]
    e2e_before = strategies_summary["A_baseline"]
    e2e_after = strategies_summary["E_bge_rerank"]

    attribution = {
        "best_chunking_strategy": best_chunking,
        "embedding_gain_vs_minilm": {
            "hit_at_1": round(raw_bge["hit_at_1"] - raw_before["hit_at_1"], 4),
            "hit_at_3": round(raw_bge["hit_at_3"] - raw_before["hit_at_3"], 4),
            "hit_at_5": round(raw_bge["hit_at_5"] - raw_before["hit_at_5"], 4),
            "mrr": round(raw_bge["mrr"] - raw_before["mrr"], 4),
            "ndcg_at_k": round(raw_bge["ndcg_at_k"] - raw_before["ndcg_at_k"], 4),
        },
        "chunking_gain_vs_baseline500": {
            "hit_at_1": round(raw_best_chunk["hit_at_1"] - raw_bge["hit_at_1"], 4),
            "hit_at_3": round(raw_best_chunk["hit_at_3"] - raw_bge["hit_at_3"], 4),
            "hit_at_5": round(raw_best_chunk["hit_at_5"] - raw_bge["hit_at_5"], 4),
            "mrr": round(raw_best_chunk["mrr"] - raw_bge["mrr"], 4),
            "ndcg_at_k": round(raw_best_chunk["ndcg_at_k"] - raw_bge["ndcg_at_k"], 4),
        },
        "rewrite_gain_vs_legacy": {
            "recall_all": round(rw_new["recall_all"] - rw_old["recall_all"], 4),
            "hit_at_5": round(rw_new["hit_at_5"] - rw_old["hit_at_5"], 4),
            "mrr": round(rw_new["mrr"] - rw_old["mrr"], 4),
        },
        "end_to_end_gain_before_vs_after": {
            "hit_at_1": round(e2e_after["hit_at_1"] - e2e_before["hit_at_1"], 4),
            "hit_at_3": round(e2e_after["hit_at_3"] - e2e_before["hit_at_3"], 4),
            "hit_at_5": round(e2e_after["hit_at_5"] - e2e_before["hit_at_5"], 4),
            "mrr": round(e2e_after["mrr"] - e2e_before["mrr"], 4),
            "ndcg_at_k": round(e2e_after["ndcg_at_k"] - e2e_before["ndcg_at_k"], 4),
            "latency_p95_delta_ms": round(e2e_after["latency_p95_ms"] - e2e_before["latency_p95_ms"], 2),
        },
    }

    saved_by_stage = {
        "embedding_bge_m3": _compute_saved_cases(
            cases, per_case_maps["A_raw"], per_case_maps["G_bge_m3_raw"], stage_label="G: Embedding BGE-M3"
        ),
        "chunking_best": _compute_saved_cases(
            cases,
            per_case_maps["G_bge_m3_raw"],
            per_case_maps[{"baseline_500": "G_bge_m3_raw", "sliding_window": "B_sliding_raw", "heading_aware": "C_heading_raw", "parent_child": "D_parent_child_raw"}[best_chunking]],
            stage_label=f"分片优化: {best_chunking}",
        ),
        "heterogeneous_rewrite": _compute_saved_cases(
            cases, per_case_maps["F_legacy_rewrite"], per_case_maps["F_hetero_rewrite"],
            perspectives_map=hetero_perspectives, stage_label="F: 三视角异构改写",
        ),
        "overall_before_vs_after": _compute_saved_cases(
            cases, per_case_maps["A_baseline"], per_case_maps["E_bge_rerank"],
            perspectives_map=hetero_perspectives, stage_label="端到端 Before -> After",
        ),
    }
    if "E_qwen_rerank" in per_case_maps:
        saved_by_stage["sota_rerank_vs_bge"] = _compute_saved_cases(
            cases,
            per_case_maps["E_bge_rerank"],
            per_case_maps.get("E_qwen_dual") or per_case_maps["E_qwen_rerank"],
            perspectives_map=hetero_perspectives,
            stage_label="SOTA 精排 (Qwen3-8B) vs BGE",
        )
    elif "E_bge_dual" in per_case_maps:
        saved_by_stage["sota_rerank_vs_bge"] = _compute_saved_cases(
            cases,
            per_case_maps["E_bge_rerank"],
            per_case_maps["E_bge_dual"],
            perspectives_map=hetero_perspectives,
            stage_label="双路术语增强 BGE vs 原句 BGE",
        )

    return {
        "dataset": dataset_key,
        "suite_name": suite_name,
        "suite_description": suite_desc,
        "total_cases": len(cases),
        "positive_cases": sum(1 for c in cases if not c.is_negative),
        "negative_cases": sum(1 for c in cases if c.is_negative),
        "top_k": top_k,
        "recall_k": recall_k,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "strategies": strategy_rows,
        "attribution": attribution,
        "saved_cases": saved_by_stage,
    }


async def run_full_step4_ablation(
    *,
    datasets: Sequence[str] = ("short", "longdoc"),
    short_suite: str = "data/eval/suites/rag_retrieval_v1.json",
    short_lite_suite: str = "data/eval/suites/rag_retrieval_lite_v1.json",
    longdoc_suite: str = "data/eval/suites/rag_longdoc_v1.json",
    longdoc_hard_suite: str = "data/eval/suites/rag_longdoc_hard_v1.json",
    short_baseline_report: str = "data/eval/rag_reports/latest.json",
    longdoc_baseline_report: str = "data/eval/rag_reports/longdoc_baseline.json",
    long_docs_dir: str = "data/eval/long_docs",
    chroma_base_dir: str = "data/chroma_ablation",
    top_k: int = 5,
    recall_k: int = 5,
    limit: int = 0,
    concurrency: int = 3,
    reset_collections: bool = False,
    best_chunking: str = "auto",
    include_llm_rerank: bool = True,
    include_laya: bool = False,
    include_sota_rerank: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """执行 Step 4 / 4.5 多数据集（short / short_lite / longdoc / longdoc_hard）消融实验并输出白皮书报告 JSON。"""
    t0 = time.monotonic()
    results: Dict[str, Dict[str, Any]] = {}
    for ds in datasets:
        if ds == "short":
            results["short"] = await run_dataset_ablation(
                "short",
                suite_path=short_suite,
                baseline_report_path=short_baseline_report,
                chroma_base_dir=chroma_base_dir,
                top_k=top_k,
                recall_k=recall_k,
                limit=limit,
                concurrency=concurrency,
                reset_collections=reset_collections,
                best_chunking_override=best_chunking,
                include_llm_rerank=include_llm_rerank,
                include_laya=include_laya,
                include_sota_rerank=include_sota_rerank,
                progress_cb=progress_cb,
            )
        elif ds == "short_lite":
            results["short_lite"] = await run_dataset_ablation(
                "short_lite",
                suite_path=short_lite_suite,
                baseline_report_path=None,
                chroma_base_dir=chroma_base_dir,
                top_k=top_k,
                recall_k=recall_k,
                limit=limit,
                concurrency=concurrency,
                reset_collections=reset_collections,
                best_chunking_override=best_chunking,
                include_llm_rerank=include_llm_rerank,
                include_laya=include_laya,
                include_sota_rerank=include_sota_rerank,
                progress_cb=progress_cb,
            )
        elif ds == "longdoc":
            results["longdoc"] = await run_dataset_ablation(
                "longdoc",
                suite_path=longdoc_suite,
                long_docs_dir=long_docs_dir,
                baseline_report_path=longdoc_baseline_report,
                chroma_base_dir=chroma_base_dir,
                top_k=top_k,
                recall_k=recall_k,
                limit=limit,
                concurrency=concurrency,
                reset_collections=reset_collections,
                best_chunking_override=best_chunking,
                include_llm_rerank=include_llm_rerank,
                include_laya=include_laya,
                include_sota_rerank=include_sota_rerank,
                progress_cb=progress_cb,
            )
        elif ds == "longdoc_hard":
            results["longdoc_hard"] = await run_dataset_ablation(
                "longdoc_hard",
                suite_path=longdoc_hard_suite,
                long_docs_dir=long_docs_dir,
                baseline_report_path=None,
                chroma_base_dir=chroma_base_dir,
                top_k=top_k,
                recall_k=recall_k,
                limit=limit,
                concurrency=concurrency,
                reset_collections=reset_collections,
                best_chunking_override=best_chunking,
                include_llm_rerank=include_llm_rerank,
                include_laya=include_laya,
                include_sota_rerank=include_sota_rerank,
                progress_cb=progress_cb,
            )
        else:
            raise ValueError(f"未知数据集: {ds!r}，可选值: short, short_lite, longdoc, longdoc_hard")

    return {
        "schema_version": "step4_ablation_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "dataset_order": [k for k in datasets if k in results],
        "datasets": results,
    }


def save_ablation_report(report: Dict[str, Any], output_path: str | pathlib.Path) -> pathlib.Path:
    target = pathlib.Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return target
