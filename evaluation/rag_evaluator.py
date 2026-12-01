"""
独立 RAG 三阶段评测器（Step 2）

支持两种工作模式：
  1. 主动三阶段评测（RAGEvaluator.evaluate_suite）：
       - Stage 1：裸向量检索（直接查 KnowledgeBase / 自定义检索函数）
       - Stage 2：Query 改写 + 多角度子查询并行召回 + 去重候选池
       - Stage 3：在同一批 Stage 2 候选集上，对 LLM / 专用 Rerank / Jev 三路重排器做公平横评
     每条用例自动生成 Step 1 兼容的 RequestTrace（含 query_rewrite / vector_recall / rerank Span）。
  2. 离线 Trace 回放评测（RAGEvaluator.evaluate_from_traces）：
       - 直接读取 Step 1 已落盘的 traces.jsonl，通过 `extract_retrieval_docs` 还原
         raw_vector / before_rerank / final 三阶段文档并计算指标。

输出完整指标：
  Hit@1 / Hit@3 / Hit@5、Recall@K、候选池 Recall@All、MRR、NDCG@K、Context Precision、
  主题隔离率、Rewrite 召回净增益、Rerank 排序净增益、负样本拒答/低分过滤率、
  各阶段 P50/P95 延迟与 Token/成本统计、分主题/分题型细分、三路重排胜负率与错题归因。
"""
from __future__ import annotations

import asyncio
import difflib
import hashlib
import inspect
import json
import logging
import math
import pathlib
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from core.llm_utils import extract_text_content
from evaluation.rerankers import BaseReranker, RerankResult
from monitor.tracing import (
    RequestTrace,
    TraceStore,
    extract_retrieval_docs,
    intern_docs_in_current_trace,
    start_span,
    trace_context,
)

logger = logging.getLogger(__name__)


# ── 文档身份哈希与目标匹配 ────────────────────────────────────────────────────

def kb_explicit_doc_hash(doc_id: str) -> str:
    """与 tooling/knowledge_base.py 完全一致的显式 document_id 哈希算法。"""
    identity = json.dumps(["explicit", doc_id], ensure_ascii=True)
    return hashlib.sha256(identity.encode()).hexdigest()


def kb_title_doc_hash(title: str) -> str:
    """与 tooling/knowledge_base.py 完全一致的 title 哈希算法。"""
    identity = json.dumps(["title", title], ensure_ascii=True)
    return hashlib.sha256(identity.encode()).hexdigest()


@dataclass
class RAGCase:
    """单条 RAG 检索金标测试用例。"""

    case_id: str
    query: str
    expected_doc_ids: List[str] = field(default_factory=list)
    expected_titles: List[str] = field(default_factory=list)
    expected_chunk_keywords: List[str] = field(default_factory=list)
    min_keyword_hits: int = 1
    expected_evidence: List[str] = field(default_factory=list)
    min_evidence_coverage: float = 0.6
    topic: Optional[str] = None
    query_type: str = "concept"
    is_negative: bool = False
    notes: str = ""

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], index: int = 0) -> "RAGCase":
        raw_ev = raw.get("expected_evidence")
        if isinstance(raw_ev, str):
            ev_list = [raw_ev.strip()] if raw_ev.strip() else []
        elif isinstance(raw_ev, list):
            ev_list = [str(x).strip() for x in raw_ev if str(x).strip()]
        else:
            ev_list = []
        raw_cov = raw.get("min_evidence_coverage", 0.6)
        try:
            cov_val = max(0.05, min(1.0, float(raw_cov)))
        except (TypeError, ValueError):
            cov_val = 0.6
        return cls(
            case_id=str(raw.get("case_id") or f"rag_{index:03d}"),
            query=str(raw["query"]).strip(),
            expected_doc_ids=[str(x) for x in (raw.get("expected_doc_ids") or []) if str(x).strip()],
            expected_titles=[str(x) for x in (raw.get("expected_titles") or []) if str(x).strip()],
            expected_chunk_keywords=[str(x) for x in (raw.get("expected_chunk_keywords") or []) if str(x).strip()],
            min_keyword_hits=max(1, int(raw.get("min_keyword_hits", 1))),
            expected_evidence=ev_list,
            min_evidence_coverage=cov_val,
            topic=raw.get("topic") if raw.get("topic") else None,
            query_type=str(raw.get("query_type") or ("negative" if raw.get("is_negative") else "concept")),
            is_negative=bool(raw.get("is_negative", False)),
            notes=str(raw.get("notes") or ""),
        )


_EVIDENCE_NORM_RE = re.compile(r"[^\u4e00-\u9fffa-zA-Z0-9]+")


def _normalize_evidence_text(text: str) -> str:
    """移除空白、标点与公式符号，仅保留中英文与数字字符，消除不同分片器换行/句号归一化差异。"""
    return _EVIDENCE_NORM_RE.sub("", str(text or "")).lower()


def compute_evidence_coverage(
    chunk_text: str,
    expected_evidence: Sequence[str],
    *,
    min_block_len: int = 6,
) -> float:
    """
    免 Chunk-ID 黄金原文区间覆盖率（Evidence Span Coverage / Recall）：
      计算单条检索切片对标准答案原文片段的连续字符覆盖比例（0.0 ~ 1.0）。
      - 完整包含时 O(n) 走快速路径返回 1.0；
      - 被硬切策略从中间截断时，通过 SequenceMatcher 只统计长度 >= min_block_len 的连续匹配块，
        如实反映“只捞出一半答案”的覆盖度折损，同时屏蔽单字巧合噪音。
    """
    ev_norms = [_normalize_evidence_text(ev) for ev in expected_evidence]
    ev_norms = [e for e in ev_norms if e]
    if not ev_norms:
        return 0.0
    chunk_norm = _normalize_evidence_text(chunk_text)
    if not chunk_norm:
        return 0.0

    total_len = sum(len(e) for e in ev_norms)
    matched_len = 0
    for ev in ev_norms:
        if ev in chunk_norm:
            matched_len += len(ev)
            continue
        threshold = min(min_block_len, len(ev))
        # 抽屉原理无损预检：任意长度 >= 2k 的连续匹配块必然完整包含至少一个步长为 k 的对齐 k-gram
        probe = max(1, threshold // 2)
        if not any(ev[i : i + probe] in chunk_norm for i in range(0, len(ev) - probe + 1, probe)):
            continue
        sm = difflib.SequenceMatcher(None, ev, chunk_norm, autojunk=False)
        for block in sm.get_matching_blocks():
            if block.size >= threshold:
                matched_len += block.size
    return round(min(1.0, matched_len / total_len), 4)


def compute_topk_evidence_recall(
    docs: Sequence[Dict[str, Any]],
    expected_evidence: Sequence[str],
    *,
    min_block_len: int = 6,
) -> float:
    """计算 Top-K 切片集合对黄金原文证据的字符级并集覆盖率（不重复计分）。"""
    ev_norms = [_normalize_evidence_text(ev) for ev in expected_evidence]
    ev_norms = [e for e in ev_norms if e]
    if not ev_norms:
        return 0.0
    chunk_norms = [
        _normalize_evidence_text(f"{d.get('title', '')}\n{d.get('content', '')}")
        for d in docs
        if isinstance(d, dict)
    ]
    chunk_norms = [c for c in chunk_norms if c]
    if not chunk_norms:
        return 0.0

    total_len = sum(len(e) for e in ev_norms)
    covered_total = 0
    for ev in ev_norms:
        if any(ev in cn for cn in chunk_norms):
            covered_total += len(ev)
            continue
        mask = bytearray(len(ev))
        threshold = min(min_block_len, len(ev))
        for cn in chunk_norms:
            sm = difflib.SequenceMatcher(None, ev, cn, autojunk=False)
            for block in sm.get_matching_blocks():
                if block.size >= threshold:
                    mask[block.a : block.a + block.size] = b"\x01" * block.size
        covered_total += sum(mask)
    return round(min(1.0, covered_total / total_len), 4)


def _build_target_lookup(case: RAGCase) -> Tuple[Dict[str, str], Dict[str, str], int]:
    """
    构建期望目标的统一映射表，返回 (id_to_canonical, title_to_canonical, total_targets)。
    同一个逻辑文档同时允许通过原始 document_id、KnowledgeBase 哈希 ID 或 title 匹配。
    """
    id_map: Dict[str, str] = {}
    title_map: Dict[str, str] = {}
    canonical_targets: List[str] = []

    if case.expected_doc_ids:
        for idx, raw_id in enumerate(case.expected_doc_ids):
            canonical = f"doc:{raw_id}"
            if canonical not in canonical_targets:
                canonical_targets.append(canonical)
            id_map[raw_id] = canonical
            id_map[kb_explicit_doc_hash(raw_id)] = canonical
            # 如果 expected_titles 与 expected_doc_ids 等长，按位置绑定同一规范目标
            if len(case.expected_titles) == len(case.expected_doc_ids):
                t = case.expected_titles[idx]
                title_map[t] = canonical
                id_map[kb_title_doc_hash(t)] = canonical
        # 若 expected_titles 数量与 expected_doc_ids 不同，则把未绑定的 title 映射到同组或独立目标
        if len(case.expected_titles) != len(case.expected_doc_ids):
            for t in case.expected_titles:
                if t not in title_map:
                    target = canonical_targets[0] if len(canonical_targets) == 1 else f"title:{t}"
                    title_map[t] = target
                    id_map[kb_title_doc_hash(t)] = target
                    if target not in canonical_targets:
                        canonical_targets.append(target)
    else:
        for t in case.expected_titles:
            canonical = f"title:{t}"
            if canonical not in canonical_targets:
                canonical_targets.append(canonical)
            title_map[t] = canonical
            id_map[kb_title_doc_hash(t)] = canonical

    return id_map, title_map, len(canonical_targets)


def match_doc_target(doc: Dict[str, Any], case: RAGCase) -> Optional[str]:
    """判断检索结果文档是否命中用例目标；命中则返回规范目标键，否则返回 None。"""
    if case.is_negative or not isinstance(doc, dict):
        return None
    id_map, title_map, total_targets = _build_target_lookup(case)
    if total_targets == 0:
        return None

    matched_canonical: Optional[str] = None
    doc_id = str(doc.get("document_id") or "").strip()
    title = str(doc.get("title") or "").strip()
    if doc_id and doc_id in id_map:
        matched_canonical = id_map[doc_id]
    elif title and title in title_map:
        matched_canonical = title_map[title]

    if matched_canonical is None:
        return None

    # 长文档段落级校验：
    # 1. 优先采用免 Chunk-ID 黄金原文区间覆盖率（Evidence Span Coverage），避免孤立关键词误判与切碎蹭分；
    # 2. 若旧测试集未配置 expected_evidence，则兼容沿用 expected_chunk_keywords 校验。
    if case.expected_evidence:
        cov = compute_evidence_coverage(f"{title}\n{doc.get('content', '')}", case.expected_evidence)
        if cov < case.min_evidence_coverage:
            return None
    elif case.expected_chunk_keywords:
        content = f"{title}\n{doc.get('content', '')}".lower()
        hits = sum(1 for kw in case.expected_chunk_keywords if kw.lower() in content)
        if hits < min(case.min_keyword_hits, len(case.expected_chunk_keywords)):
            return None

    return matched_canonical


# ── 单条检索指标计算（纯函数）──────────────────────────────────────────────────

def compute_ranking_metrics(
    docs: Sequence[Dict[str, Any]],
    case: RAGCase,
    *,
    top_k: int = 5,
    negative_score_threshold: float = 0.35,
) -> Dict[str, Any]:
    """对单条用例的某阶段检索结果计算全套排序/召回/隔离指标。"""
    sliced = list(docs[:top_k])
    _, _, total_expected = _build_target_lookup(case)

    # 主题隔离率
    topic_isolation: Optional[float] = None
    if case.topic and sliced:
        topic_matches = sum(1 for d in sliced if isinstance(d, dict) and d.get("topic") == case.topic)
        topic_isolation = round(topic_matches / len(sliced), 4)

    if case.is_negative:
        scores: List[float] = []
        nouls: List[float] = []
        for d in sliced:
            if not isinstance(d, dict):
                continue
            s = d.get("rerank_score")
            if s is None:
                s = d.get("score")
            if isinstance(s, (int, float)) and not isinstance(s, bool):
                scores.append(float(s))
            nv = d.get("jev_noul")
            if isinstance(nv, (int, float)) and not isinstance(nv, bool):
                nouls.append(float(nv))
        max_score = max(scores) if scores else 0.0
        max_noul = max(nouls) if nouls else None
        # 如果没有任何高置信度文档（或 Jev noul 全部低于 0.2），视为成功识别为无覆盖
        if max_noul is not None:
            rejected = max_noul < 0.2
        else:
            rejected = (not sliced) or (max_score < negative_score_threshold)
        return {
            "is_negative": True,
            "result_count": len(sliced),
            "max_score": round(max_score, 4),
            "max_jev_noul": round(max_noul, 4) if max_noul is not None else None,
            "negative_rejected": rejected,
            "topic_isolation": topic_isolation,
            "matched_targets": [],
            "first_hit_rank": None,
        }

    # 正样本逐位匹配
    per_pos_target: List[Optional[str]] = [match_doc_target(d, case) for d in sliced]
    first_hit_rank: Optional[int] = None
    for idx, target in enumerate(per_pos_target):
        if target is not None:
            first_hit_rank = idx + 1
            break

    def _hit_at(k: int) -> float:
        return 1.0 if any(t is not None for t in per_pos_target[:k]) else 0.0

    # 覆盖的不同目标数（防止同篇文档多个 chunk 重复抬高 Recall 与 NDCG）
    unique_hits_at_k = list(dict.fromkeys(t for t in per_pos_target if t is not None))
    recall_k = round(len(unique_hits_at_k) / total_expected, 4) if total_expected else 0.0

    # 全候选池召回率（docs 完整列表，不截断到 top_k）
    all_targets = list(dict.fromkeys(t for d in docs if (t := match_doc_target(d, case)) is not None))
    recall_all = round(len(all_targets) / total_expected, 4) if total_expected else 0.0

    mrr = round(1.0 / first_hit_rank, 4) if first_hit_rank is not None else 0.0

    # NDCG@K（去重：同一逻辑目标只在首次出现位置计入增益）
    seen_targets = set()
    dcg = 0.0
    for idx, target in enumerate(per_pos_target):
        if target is not None and target not in seen_targets:
            seen_targets.add(target)
            dcg += 1.0 / math.log2(idx + 2)
    ideal_hits = min(total_expected, top_k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    ndcg_k = round(dcg / idcg, 4) if idcg > 0 else 0.0

    relevant_count = sum(1 for t in per_pos_target if t is not None)
    context_precision = round(relevant_count / len(sliced), 4) if sliced else 0.0

    evidence_recall_k: Optional[float] = None
    top1_evidence_cov: Optional[float] = None
    if case.expected_evidence:
        evidence_recall_k = compute_topk_evidence_recall(sliced, case.expected_evidence)
        if sliced and isinstance(sliced[0], dict):
            top1_evidence_cov = compute_evidence_coverage(
                f"{sliced[0].get('title', '')}\n{sliced[0].get('content', '')}",
                case.expected_evidence,
            )
        else:
            top1_evidence_cov = 0.0

    return {
        "is_negative": False,
        "result_count": len(sliced),
        "hit_at_1": _hit_at(1),
        "hit_at_3": _hit_at(3),
        "hit_at_5": _hit_at(5),
        "recall_at_k": recall_k,
        "recall_all": recall_all,
        "mrr": mrr,
        "ndcg_at_k": ndcg_k,
        "context_precision": context_precision,
        "evidence_recall_at_k": evidence_recall_k,
        "top1_evidence_coverage": top1_evidence_cov,
        "topic_isolation": topic_isolation,
        "matched_targets": unique_hits_at_k,
        "first_hit_rank": first_hit_rank,
    }


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(float(ordered[lo]), 2)
    frac = idx - lo
    return round(float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac), 2)


def _mean(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def _compact_doc_preview(doc: Dict[str, Any], *, max_chars: int = 240) -> Dict[str, Any]:
    """用于报告展示的文档摘要卡片（保留关键元信息与分数，避免报告体积过大）。"""
    content = str(doc.get("content") or "")
    out: Dict[str, Any] = {
        "title": doc.get("title", ""),
        "document_id": doc.get("document_id", ""),
        "topic": doc.get("topic"),
        "chunk": doc.get("chunk", 0),
        "vector_score": doc.get("score"),
        "snippet": content[:max_chars] + ("..." if len(content) > max_chars else ""),
    }
    if "rerank_score" in doc:
        out["rerank_score"] = doc["rerank_score"]
    if "jev_noul" in doc:
        out["jev_noul"] = doc["jev_noul"]
    if "below_filter_threshold" in doc:
        out["below_filter_threshold"] = doc["below_filter_threshold"]
    return out


# ── Query 改写与候选合并工具 ──────────────────────────────────────────────────

def _dedupe_docs(doc_lists: Sequence[Sequence[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """与 MCPToolManager.search_with_rewrite 保持完全一致的去重逻辑。"""
    seen = set()
    merged: List[Dict[str, Any]] = []
    for docs in doc_lists:
        for item in docs:
            identity = (
                {k: item.get(k) for k in ("document_id", "title", "content", "chunk")}
                if isinstance(item, dict) and "content" in item
                else item
            )
            key = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if key not in seen:
                seen.add(key)
                merged.append(item)
    return merged


async def default_llm_rewrite_query(
    client: Any,
    model: str,
    query: str,
    n: int = 3,
    timeout_s: float = 12.0,
    *,
    strategy: str = "legacy",
) -> Tuple[List[str], int, int, Optional[str]]:
    """
    复用 `tooling.query_rewrite` 的共享改写实现，
    支持 `legacy`（Step 2 同质改写）与 `heterogeneous`（Step 4 三视角异构改写）。
    返回 (sub_queries, input_tokens, output_tokens, error)。
    """
    from tooling.query_rewrite import execute_query_rewrite

    res = await execute_query_rewrite(
        query,
        strategy=strategy,
        n=n,
        model=model,
        timeout_s=timeout_s,
        anthropic_client=client,
    )
    return res.sub_queries, res.input_tokens, res.output_tokens, res.error


async def heterogeneous_rewrite_query(
    client: Any,
    model: str,
    query: str,
    timeout_s: float = 12.0,
) -> Tuple[List[str], int, int, Optional[str]]:
    """Step 4 实验 F：三视角异构 Query 改写（原始 + 术语化 + HyDE + Step-Back）。"""
    return await default_llm_rewrite_query(
        client,
        model,
        query,
        n=3,
        timeout_s=timeout_s,
        strategy="heterogeneous",
    )


# ── 核心评测器 ────────────────────────────────────────────────────────────────

SearchFn = Callable[[str, int, Optional[str]], Awaitable[List[Dict[str, Any]]]]
RewriteFn = Callable[[str, int], Awaitable[List[str]]]


class RAGEvaluator:
    """
    独立 RAG 三阶段评测器（Step 2）。

    Stage 1（裸向量）→ Stage 2（Query 改写 + 并行召回）→ Stage 3（LLM / 专用 Rerank / Jev 三方横评）
    """

    def __init__(
        self,
        *,
        search_fn: Optional[SearchFn] = None,
        rewrite_fn: Optional[RewriteFn] = None,
        rerankers: Optional[Sequence[BaseReranker]] = None,
        top_k: int = 5,
        recall_k: int = 5,
        rewrite_n: int = 3,
        enable_rewrite: bool = True,
        negative_score_threshold: float = 0.35,
        trace_store: Optional[TraceStore] = None,
    ):
        self.search_fn = search_fn
        self.rewrite_fn = rewrite_fn
        self.rerankers: List[BaseReranker] = list(rerankers or [])
        self.top_k = top_k
        self.recall_k = max(recall_k, top_k)
        self.rewrite_n = rewrite_n
        self.enable_rewrite = enable_rewrite
        self.negative_score_threshold = negative_score_threshold
        self.trace_store = trace_store

    async def evaluate_case(self, case: RAGCase) -> Dict[str, Any]:
        """对单条用例执行完整三阶段评测并记录嵌套 RequestTrace。"""
        if self.search_fn is None:
            raise RuntimeError("evaluate_case 需要提供 search_fn")

        trace = RequestTrace(
            user_id="rag_eval",
            conv_id=case.case_id,
            query=case.query,
            metadata={"source": "rag_eval", "topic": case.topic, "query_type": case.query_type},
        )
        with trace_context(trace):
            with start_span(
                "retrieval:rag_eval",
                kind="retrieval",
                case_id=case.case_id,
                query=case.query,
                topic=case.topic,
                top_k=self.top_k,
                recall_k=self.recall_k,
            ) as ret_span:
                # ── Stage 1：裸向量检索 ───────────────────────────────────────
                t_raw = time.monotonic()
                with start_span(
                    "vector_recall:raw",
                    kind="vector_recall",
                    sub_query=case.query,
                    top_k=self.recall_k,
                    topic=case.topic,
                ) as raw_span:
                    raw_docs = await self.search_fn(case.query, self.recall_k, case.topic)
                    raw_span.update_attributes({
                        "hit_count": len(raw_docs),
                        "results": intern_docs_in_current_trace(raw_docs),
                    })
                stage1_latency_ms = round((time.monotonic() - t_raw) * 1000, 2)
                stage1_metrics = compute_ranking_metrics(
                    raw_docs,
                    case,
                    top_k=self.top_k,
                    negative_score_threshold=self.negative_score_threshold,
                )

                # ── Stage 2：Query 改写 + 并行召回 + 去重 ─────────────────────
                t_rw_total = time.monotonic()
                rewrite_latency_ms = 0.0
                if self.enable_rewrite and self.rewrite_fn is not None:
                    t_rw = time.monotonic()
                    with start_span("query_rewrite", kind="query_rewrite", query=case.query, n=self.rewrite_n) as rw_span:
                        try:
                            sub_queries = await self.rewrite_fn(case.query, self.rewrite_n)
                            if not sub_queries:
                                sub_queries = [case.query]
                            elif case.query not in sub_queries:
                                sub_queries = [case.query, *sub_queries]
                            rw_span.set_attribute("sub_queries", sub_queries)
                        except Exception as ex:
                            logger.warning("case=%s 查询改写异常，回退原始查询: %s", case.case_id, ex)
                            rw_span.set_error(ex)
                            sub_queries = [case.query]
                    rewrite_latency_ms = round((time.monotonic() - t_rw) * 1000, 2)
                else:
                    sub_queries = [case.query]

                ret_span.set_attribute("sub_queries", sub_queries)

                extra_queries = [q for q in sub_queries if q != case.query]
                extra_doc_lists: List[List[Dict[str, Any]]] = []
                if extra_queries:
                    async def _recall_sub(sq: str) -> List[Dict[str, Any]]:
                        with start_span(
                            "vector_recall:sub",
                            kind="vector_recall",
                            sub_query=sq,
                            top_k=self.recall_k,
                            topic=case.topic,
                        ) as sp:
                            docs = await self.search_fn(sq, self.recall_k, case.topic)
                            sp.update_attributes({
                                "hit_count": len(docs),
                                "results": intern_docs_in_current_trace(docs),
                            })
                            return docs

                    extra_doc_lists = list(await asyncio.gather(*(_recall_sub(q) for q in extra_queries)))

                candidates = _dedupe_docs([raw_docs, *extra_doc_lists])
                stage2_latency_ms = round(stage1_latency_ms + (time.monotonic() - t_rw_total) * 1000, 2)
                ret_span.update_attributes({
                    "candidate_count": len(candidates),
                    "candidates_before_rerank": intern_docs_in_current_trace(candidates),
                })

                stage2_metrics = compute_ranking_metrics(
                    candidates,
                    case,
                    top_k=self.top_k,
                    negative_score_threshold=self.negative_score_threshold,
                )

                # ── Stage 3：三方重排横评（同一候选池公平对比）────────────────
                stage3_results: Dict[str, Dict[str, Any]] = {}
                primary_final_docs: List[Dict[str, Any]] = candidates[: self.top_k]

                for rr in self.rerankers:
                    rr_res: RerankResult = await rr.rerank(case.query, candidates, top_k=self.top_k)
                    rr_metrics = compute_ranking_metrics(
                        rr_res.docs,
                        case,
                        top_k=self.top_k,
                        negative_score_threshold=self.negative_score_threshold,
                    )
                    stage3_results[rr.name] = {
                        "reranker": rr.name,
                        "model": rr_res.model,
                        "reranked": rr_res.reranked,
                        "latency_ms": rr_res.latency_ms,
                        "input_tokens": rr_res.input_tokens,
                        "output_tokens": rr_res.output_tokens,
                        "estimated_cost_usd": rr_res.estimated_cost_usd,
                        "filtered_out_count": len(rr_res.filtered_out),
                        "error": rr_res.error,
                        "extra": rr_res.extra,
                        "metrics": rr_metrics,
                        "top_docs": [_compact_doc_preview(d) for d in rr_res.docs[: self.top_k]],
                    }
                    if not primary_final_docs or rr.name == self.rerankers[0].name:
                        primary_final_docs = rr_res.docs

                ret_span.update_attributes({
                    "success": True,
                    "result_count": len(primary_final_docs),
                    "final_results": intern_docs_in_current_trace(primary_final_docs),
                })

        trace.finalize()
        if self.trace_store is not None:
            self.trace_store.append(trace)

        diagnosis = _diagnose_case(case, stage1_metrics, stage2_metrics, stage3_results)

        return {
            "case_id": case.case_id,
            "query": case.query,
            "topic": case.topic or "auto",
            "query_type": case.query_type,
            "is_negative": case.is_negative,
            "expected_doc_ids": case.expected_doc_ids,
            "expected_titles": case.expected_titles,
            "notes": case.notes,
            "trace_id": trace.request_id,
            "sub_queries": sub_queries,
            "candidate_count": len(candidates),
            "stage1_raw": {
                "latency_ms": stage1_latency_ms,
                "metrics": stage1_metrics,
                "top_docs": [_compact_doc_preview(d) for d in raw_docs[: self.top_k]],
            },
            "stage2_rewrite": {
                "latency_ms": stage2_latency_ms,
                "rewrite_only_ms": rewrite_latency_ms,
                "metrics": stage2_metrics,
                "top_docs": [_compact_doc_preview(d) for d in candidates[: self.top_k]],
            },
            "stage3_rerankers": stage3_results,
            "diagnosis": diagnosis,
        }

    async def evaluate_suite(
        self,
        cases: Sequence[RAGCase],
        *,
        suite_name: str = "rag_retrieval_v1",
        suite_description: str = "",
        concurrency: int = 1,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict[str, Any]:
        """运行整套 RAG 测试集并输出完整三阶段对比与三方重排选型报告。"""
        t0 = time.monotonic()
        total = len(cases)
        case_results: List[Optional[Dict[str, Any]]] = [None] * total
        completed = 0
        sem = asyncio.Semaphore(max(1, concurrency))

        async def _run_one(idx: int, case: RAGCase) -> None:
            nonlocal completed
            async with sem:
                res = await self.evaluate_case(case)
                case_results[idx] = res
                completed += 1
                if progress_cb is not None:
                    progress_cb(completed, total, case.case_id)

        await asyncio.gather(*(_run_one(i, c) for i, c in enumerate(cases)))
        final_cases = [r for r in case_results if r is not None]
        elapsed_s = round(time.monotonic() - t0, 2)

        return aggregate_rag_report(
            final_cases,
            suite_name=suite_name,
            suite_description=suite_description,
            top_k=self.top_k,
            recall_k=self.recall_k,
            reranker_order=[r.name for r in self.rerankers],
            elapsed_s=elapsed_s,
        )

    @staticmethod
    def evaluate_from_traces(
        traces: Iterable[Dict[str, Any]],
        cases: Sequence[RAGCase],
        *,
        suite_name: str = "offline_traces",
        top_k: int = 5,
        negative_score_threshold: float = 0.35,
    ) -> Dict[str, Any]:
        """
        离线模式：直接读取 Step 1 已落盘的 traces.jsonl（按 message 或 conv_id 匹配用例），
        用 `extract_retrieval_docs` 还原 raw_vector / before_rerank / final 三阶段文档并评测。
        """
        trace_by_conv: Dict[str, Dict[str, Any]] = {}
        trace_by_msg: Dict[str, Dict[str, Any]] = {}
        for tr in traces:
            if not isinstance(tr, dict):
                continue
            conv_id = str(tr.get("conv_id") or "").strip()
            msg = str(tr.get("query") or tr.get("message") or "").strip()
            if conv_id:
                trace_by_conv[conv_id] = tr
            if msg:
                trace_by_msg[msg] = tr

        case_results: List[Dict[str, Any]] = []
        for case in cases:
            tr = trace_by_conv.get(case.case_id) or trace_by_msg.get(case.query)
            if tr is None:
                continue
            raw_docs = extract_retrieval_docs(tr, stage="raw_vector")
            before_docs = extract_retrieval_docs(tr, stage="before_rerank")
            final_docs = extract_retrieval_docs(tr, stage="final")

            s1_m = compute_ranking_metrics(
                raw_docs, case, top_k=top_k, negative_score_threshold=negative_score_threshold
            )
            s2_m = compute_ranking_metrics(
                before_docs or raw_docs, case, top_k=top_k, negative_score_threshold=negative_score_threshold
            )
            s3_m = compute_ranking_metrics(
                final_docs or before_docs or raw_docs,
                case,
                top_k=top_k,
                negative_score_threshold=negative_score_threshold,
            )

            # 提取 Trace 中的重排耗时与模型
            rerank_spans = [sp for sp in (tr.get("spans") or []) if sp.get("kind") == "rerank"]
            rr_latency = round(sum(float(sp.get("duration_ms") or 0.0) for sp in rerank_spans), 2)
            rr_model = next((sp.get("model") for sp in rerank_spans if sp.get("model")), "trace_rerank")
            rr_in_tok = sum(int(sp.get("input_tokens") or 0) for sp in rerank_spans)
            rr_out_tok = sum(int(sp.get("output_tokens") or 0) for sp in rerank_spans)

            s3_map = {
                "trace_final": {
                    "reranker": "trace_final",
                    "model": str(rr_model),
                    "reranked": bool(rerank_spans),
                    "latency_ms": rr_latency,
                    "input_tokens": rr_in_tok,
                    "output_tokens": rr_out_tok,
                    "estimated_cost_usd": 0.0,
                    "filtered_out_count": 0,
                    "error": None,
                    "extra": {},
                    "metrics": s3_m,
                    "top_docs": [_compact_doc_preview(d) for d in final_docs[:top_k]],
                }
            }
            case_results.append({
                "case_id": case.case_id,
                "query": case.query,
                "topic": case.topic or "auto",
                "query_type": case.query_type,
                "is_negative": case.is_negative,
                "expected_doc_ids": case.expected_doc_ids,
                "expected_titles": case.expected_titles,
                "notes": case.notes,
                "trace_id": tr.get("request_id", ""),
                "sub_queries": [],
                "candidate_count": len(before_docs),
                "stage1_raw": {
                    "latency_ms": 0.0,
                    "metrics": s1_m,
                    "top_docs": [_compact_doc_preview(d) for d in raw_docs[:top_k]],
                },
                "stage2_rewrite": {
                    "latency_ms": 0.0,
                    "rewrite_only_ms": 0.0,
                    "metrics": s2_m,
                    "top_docs": [_compact_doc_preview(d) for d in (before_docs or raw_docs)[:top_k]],
                },
                "stage3_rerankers": s3_map,
                "diagnosis": _diagnose_case(case, s1_m, s2_m, s3_map),
            })

        return aggregate_rag_report(
            case_results,
            suite_name=suite_name,
            suite_description="离线 Trace 回放评测（基于 Step 1 traces.jsonl）",
            top_k=top_k,
            recall_k=top_k,
            reranker_order=["trace_final"] if case_results else [],
            elapsed_s=0.0,
        )


# ── 错题归因与全局报告聚合 ────────────────────────────────────────────────────

def _diagnose_case(
    case: RAGCase,
    s1: Dict[str, Any],
    s2: Dict[str, Any],
    s3_map: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """为单条用例生成自动错题归因标签，便于可视化大屏筛选定位。"""
    tags: List[str] = []
    if case.is_negative:
        any_fp = not s1.get("negative_rejected", True) or any(
            not r["metrics"].get("negative_rejected", True) for r in s3_map.values()
        )
        if any_fp:
            tags.append("negative_false_positive")
        else:
            tags.append("negative_ok")
        return {"primary": tags[0], "tags": tags}

    s1_hit = s1.get("hit_at_5", 0.0) > 0
    s2_pool_hit = s2.get("recall_all", 0.0) > 0
    s2_mrr = s2.get("mrr", 0.0)

    if not s2_pool_hit:
        tags.append("missed_recall")
    elif not s1_hit and s2_pool_hit:
        tags.append("missed_raw_saved_by_rewrite")

    regressions: List[str] = []
    wins: List[str] = []
    for name, rr_data in s3_map.items():
        rm = rr_data["metrics"]
        rr_mrr = rm.get("mrr", 0.0)
        if s2_pool_hit and rm.get("hit_at_5", 0.0) == 0.0:
            regressions.append(name)
            tags.append(f"rerank_dropped:{name}")
        elif rr_mrr + 1e-6 < s2_mrr:
            regressions.append(name)
            tags.append(f"rerank_regression:{name}")
        elif rr_mrr > s2_mrr + 1e-6 or (rm.get("hit_at_1", 0.0) > s2.get("hit_at_1", 0.0)):
            wins.append(name)
            tags.append(f"rerank_win:{name}")

    if "missed_recall" in tags:
        primary = "missed_recall"
    elif regressions:
        primary = "rerank_regression"
    elif "missed_raw_saved_by_rewrite" in tags:
        primary = "rewrite_saved"
    elif wins:
        primary = "rerank_improved"
    else:
        primary = "ok"

    return {
        "primary": primary,
        "tags": tags,
        "regressed_rerankers": regressions,
        "improved_rerankers": wins,
    }


def _aggregate_stage_metrics(
    cases: Sequence[Dict[str, Any]],
    extractor: Callable[[Dict[str, Any]], Dict[str, Any]],
    latency_extractor: Callable[[Dict[str, Any]], float],
) -> Dict[str, Any]:
    pos_metrics = [extractor(c) for c in cases if not c["is_negative"]]
    neg_metrics = [extractor(c) for c in cases if c["is_negative"]]
    latencies = [latency_extractor(c) for c in cases]
    iso_vals = [
        m["topic_isolation"]
        for m in (*pos_metrics, *neg_metrics)
        if m.get("topic_isolation") is not None
    ]
    ev_recall_vals = [
        float(m["evidence_recall_at_k"])
        for m in pos_metrics
        if m.get("evidence_recall_at_k") is not None
    ]
    top1_ev_vals = [
        float(m["top1_evidence_coverage"])
        for m in pos_metrics
        if m.get("top1_evidence_coverage") is not None
    ]

    return {
        "positive_count": len(pos_metrics),
        "negative_count": len(neg_metrics),
        "hit_at_1": _mean([m.get("hit_at_1", 0.0) for m in pos_metrics]),
        "hit_at_3": _mean([m.get("hit_at_3", 0.0) for m in pos_metrics]),
        "hit_at_5": _mean([m.get("hit_at_5", 0.0) for m in pos_metrics]),
        "recall_at_k": _mean([m.get("recall_at_k", 0.0) for m in pos_metrics]),
        "recall_all": _mean([m.get("recall_all", 0.0) for m in pos_metrics]),
        "mrr": _mean([m.get("mrr", 0.0) for m in pos_metrics]),
        "ndcg_at_k": _mean([m.get("ndcg_at_k", 0.0) for m in pos_metrics]),
        "context_precision": _mean([m.get("context_precision", 0.0) for m in pos_metrics]),
        "evidence_recall_at_k": _mean(ev_recall_vals) if ev_recall_vals else None,
        "top1_evidence_coverage": _mean(top1_ev_vals) if top1_ev_vals else None,
        "topic_isolation_rate": _mean(iso_vals) if iso_vals else None,
        "negative_rejection_rate": (
            _mean([1.0 if m.get("negative_rejected") else 0.0 for m in neg_metrics])
            if neg_metrics
            else None
        ),
        "latency_avg_ms": round(_mean(latencies), 2) if latencies else 0.0,
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
    }


def _compute_reranker_comparison(
    cases: Sequence[Dict[str, Any]],
    stage2_summary: Dict[str, Any],
    reranker_order: Sequence[str],
) -> Dict[str, Any]:
    """生成 Stage 3 三方重排横评汇总（精度、净增益、延迟、成本、逐题胜率与推荐结论）。"""
    if not reranker_order:
        return {"rerankers": {}, "recommended": None, "recommendation_reason": "未启用任何 Stage 3 重排器"}

    pos_cases = [c for c in cases if not c["is_negative"]]
    per_reranker: Dict[str, Dict[str, Any]] = {}

    # 统计逐题胜出（按 NDCG@K，平局看 MRR，再平局看 Hit@1）
    win_counts = {name: 0 for name in reranker_order}
    tie_counts = {name: 0 for name in reranker_order}
    for c in pos_cases:
        scored: List[Tuple[Tuple[float, float, float], str]] = []
        for name in reranker_order:
            rr = c["stage3_rerankers"].get(name)
            if not rr:
                continue
            m = rr["metrics"]
            scored.append(((m.get("ndcg_at_k", 0.0), m.get("mrr", 0.0), m.get("hit_at_1", 0.0)), name))
        if not scored:
            continue
        best_tuple = max(x[0] for x in scored)
        winners = [name for score_tuple, name in scored if score_tuple == best_tuple]
        if len(winners) == 1:
            win_counts[winners[0]] += 1
        else:
            for w in winners:
                tie_counts[w] += 1

    for name in reranker_order:
        valid_cases = [c for c in cases if name in c["stage3_rerankers"]]
        if not valid_cases:
            continue
        agg = _aggregate_stage_metrics(
            valid_cases,
            extractor=lambda c, n=name: c["stage3_rerankers"][n]["metrics"],
            latency_extractor=lambda c, n=name: float(c["stage3_rerankers"][n]["latency_ms"]),
        )
        rr_rows = [c["stage3_rerankers"][name] for c in valid_cases]
        total_in_tok = sum(int(r.get("input_tokens") or 0) for r in rr_rows)
        total_out_tok = sum(int(r.get("output_tokens") or 0) for r in rr_rows)
        total_cost = round(sum(float(r.get("estimated_cost_usd") or 0.0) for r in rr_rows), 6)
        error_count = sum(1 for r in rr_rows if not r.get("reranked"))
        filtered_total = sum(int(r.get("filtered_out_count") or 0) for r in rr_rows)
        model_name = next((r.get("model") for r in rr_rows if r.get("model")), name)
        mode_name = next(((r.get("extra") or {}).get("mode") for r in rr_rows if (r.get("extra") or {}).get("mode")), None)

        agg.update({
            "reranker": name,
            "model": model_name,
            "mode": mode_name,
            "total_input_tokens": total_in_tok,
            "total_output_tokens": total_out_tok,
            "total_cost_usd": total_cost,
            "avg_cost_per_query_usd": round(total_cost / len(rr_rows), 7) if rr_rows else 0.0,
            "success_rate": round((len(rr_rows) - error_count) / len(rr_rows), 4) if rr_rows else 0.0,
            "error_count": error_count,
            "filtered_out_total": filtered_total,
            "win_count": win_counts.get(name, 0),
            "tie_count": tie_counts.get(name, 0),
            "win_rate": round(win_counts.get(name, 0) / len(pos_cases), 4) if pos_cases else 0.0,
            # 相对 Stage 2 的排序净增益
            "gain_vs_stage2": {
                "hit_at_1": round(agg["hit_at_1"] - stage2_summary["hit_at_1"], 4),
                "hit_at_3": round(agg["hit_at_3"] - stage2_summary["hit_at_3"], 4),
                "mrr": round(agg["mrr"] - stage2_summary["mrr"], 4),
                "ndcg_at_k": round(agg["ndcg_at_k"] - stage2_summary["ndcg_at_k"], 4),
            },
        })
        per_reranker[name] = agg

    # 综合推荐逻辑：以质量分（NDCG@K * 0.45 + MRR * 0.35 + Hit@1 * 0.20）为主，
    # 若前两名质量分差距在 1% 以内，优先推荐 P95 延迟更低且成本更低者。
    recommended = None
    reason = ""
    if per_reranker:
        def _quality_score(m: Dict[str, Any]) -> float:
            return m["ndcg_at_k"] * 0.45 + m["mrr"] * 0.35 + m["hit_at_1"] * 0.20

        ranked = sorted(
            per_reranker.items(),
            key=lambda kv: (
                round(_quality_score(kv[1]), 4),
                -kv[1]["latency_p95_ms"],
                -kv[1]["total_cost_usd"],
            ),
            reverse=True,
        )
        top_name, top_m = ranked[0]
        top_q = _quality_score(top_m)
        close_contenders = [
            (n, m) for n, m in ranked if top_q - _quality_score(m) <= 0.01 and m["success_rate"] >= 0.9
        ]
        if len(close_contenders) > 1:
            best_name, best_m = min(
                close_contenders,
                key=lambda kv: (kv[1]["latency_p95_ms"], kv[1]["total_cost_usd"]),
            )
            recommended = best_name
            reason = (
                f"{best_name} ({best_m['model']}) 排序质量与第一梯队持平"
                f"（NDCG={best_m['ndcg_at_k']:.3f}, MRR={best_m['mrr']:.3f}），"
                f"且 P95 延迟仅 {best_m['latency_p95_ms']:.0f}ms、总成本 ${best_m['total_cost_usd']:.5f}，性价比最优。"
            )
        else:
            recommended = top_name
            reason = (
                f"{top_name} ({top_m['model']}) 综合排序精度领先"
                f"（NDCG={top_m['ndcg_at_k']:.3f}, MRR={top_m['mrr']:.3f}, Hit@1={top_m['hit_at_1']:.3f}，"
                f"P95 延迟 {top_m['latency_p95_ms']:.0f}ms）。"
            )

    return {
        "rerankers": per_reranker,
        "recommended": recommended,
        "recommendation_reason": reason,
    }


def _aggregate_breakdown(
    cases: Sequence[Dict[str, Any]],
    group_key: str,
    reranker_order: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for c in cases:
        k = str(c.get(group_key) or "other")
        groups.setdefault(k, []).append(c)

    out: Dict[str, Dict[str, Any]] = {}
    for k, sub in sorted(groups.items()):
        s1 = _aggregate_stage_metrics(
            sub,
            extractor=lambda c: c["stage1_raw"]["metrics"],
            latency_extractor=lambda c: float(c["stage1_raw"]["latency_ms"]),
        )
        s2 = _aggregate_stage_metrics(
            sub,
            extractor=lambda c: c["stage2_rewrite"]["metrics"],
            latency_extractor=lambda c: float(c["stage2_rewrite"]["latency_ms"]),
        )
        s3 = {}
        for name in reranker_order:
            valid = [c for c in sub if name in c["stage3_rerankers"]]
            if valid:
                s3[name] = _aggregate_stage_metrics(
                    valid,
                    extractor=lambda c, n=name: c["stage3_rerankers"][n]["metrics"],
                    latency_extractor=lambda c, n=name: float(c["stage3_rerankers"][n]["latency_ms"]),
                )
        out[k] = {
            "count": len(sub),
            "stage1_raw": s1,
            "stage2_rewrite": s2,
            "stage3_rerankers": s3,
        }
    return out


def aggregate_rag_report(
    cases: Sequence[Dict[str, Any]],
    *,
    suite_name: str,
    suite_description: str,
    top_k: int,
    recall_k: int,
    reranker_order: Sequence[str],
    elapsed_s: float,
) -> Dict[str, Any]:
    """把逐题结果汇总为完整 JSON 评测报告（直接供 CLI 落盘与第 2 期 RAG 可视化大屏消费）。"""
    stage1_summary = _aggregate_stage_metrics(
        cases,
        extractor=lambda c: c["stage1_raw"]["metrics"],
        latency_extractor=lambda c: float(c["stage1_raw"]["latency_ms"]),
    )
    stage2_summary = _aggregate_stage_metrics(
        cases,
        extractor=lambda c: c["stage2_rewrite"]["metrics"],
        latency_extractor=lambda c: float(c["stage2_rewrite"]["latency_ms"]),
    )

    rewrite_gain = {
        "hit_at_1": round(stage2_summary["hit_at_1"] - stage1_summary["hit_at_1"], 4),
        "hit_at_3": round(stage2_summary["hit_at_3"] - stage1_summary["hit_at_3"], 4),
        "hit_at_5": round(stage2_summary["hit_at_5"] - stage1_summary["hit_at_5"], 4),
        "recall_at_k": round(stage2_summary["recall_at_k"] - stage1_summary["recall_at_k"], 4),
        "recall_all": round(stage2_summary["recall_all"] - stage1_summary["recall_all"], 4),
        "mrr": round(stage2_summary["mrr"] - stage1_summary["mrr"], 4),
        "ndcg_at_k": round(stage2_summary["ndcg_at_k"] - stage1_summary["ndcg_at_k"], 4),
    }

    comparison = _compute_reranker_comparison(cases, stage2_summary, reranker_order)

    # 错题归因统计
    diagnosis_counts: Dict[str, int] = {}
    for c in cases:
        p = (c.get("diagnosis") or {}).get("primary", "ok")
        diagnosis_counts[p] = diagnosis_counts.get(p, 0) + 1

    return {
        "schema_version": "rag_eval_v2",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "suite_name": suite_name,
        "suite_description": suite_description,
        "top_k": top_k,
        "recall_k": recall_k,
        "total_cases": len(cases),
        "positive_cases": sum(1 for c in cases if not c["is_negative"]),
        "negative_cases": sum(1 for c in cases if c["is_negative"]),
        "elapsed_s": elapsed_s,
        "reranker_order": list(reranker_order),
        "stages": {
            "stage1_raw": stage1_summary,
            "stage2_rewrite": stage2_summary,
            "rewrite_gain": rewrite_gain,
            "stage3_comparison": comparison,
        },
        "breakdowns": {
            "by_topic": _aggregate_breakdown(cases, "topic", reranker_order),
            "by_query_type": _aggregate_breakdown(cases, "query_type", reranker_order),
        },
        "diagnosis_counts": diagnosis_counts,
        "cases": list(cases),
    }


def load_rag_suite(path: pathlib.Path | str) -> Tuple[str, str, List[RAGCase]]:
    """加载版本化 RAG 金标测试集 JSON。"""
    p = pathlib.Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    suite_name = str(raw.get("suite_name") or p.stem)
    suite_desc = str(raw.get("description") or "")
    cases = [RAGCase.from_dict(item, idx) for idx, item in enumerate(raw.get("cases") or [])]
    return suite_name, suite_desc, cases


def save_rag_report(report: Dict[str, Any], output_path: pathlib.Path | str) -> pathlib.Path:
    target = pathlib.Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


async def augment_rag_report_with_rerankers(
    report: Dict[str, Any],
    *,
    cases: Sequence[RAGCase],
    traces: Iterable[Dict[str, Any]],
    rerankers: Sequence[BaseReranker],
    negative_score_threshold: float = 0.35,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """
    在已有评测报告和对应 Trace 的同一批 Stage 2 候选池上增量补跑新的 Stage 3 重排器
    （例如在已跑完 llm + rerank 的基线上，零重复开销、100% 同候选集公平补跑本地 Laya）。
    """
    t0 = time.monotonic()
    top_k = int(report.get("top_k") or 5)
    recall_k = int(report.get("recall_k") or top_k)
    case_map = {c.case_id: c for c in cases}

    trace_by_req: Dict[str, Dict[str, Any]] = {}
    trace_by_conv: Dict[str, Dict[str, Any]] = {}
    for tr in traces:
        if not isinstance(tr, dict):
            continue
        rid = str(tr.get("request_id") or "").strip()
        cid = str(tr.get("conv_id") or "").strip()
        if rid:
            trace_by_req[rid] = tr
        if cid:
            trace_by_conv[cid] = tr

    updated_cases: List[Dict[str, Any]] = []
    report_cases = report.get("cases") or []
    total = len(report_cases)

    for idx, row in enumerate(report_cases):
        case_id = str(row["case_id"])
        case = case_map.get(case_id)
        if case is None:
            case = RAGCase.from_dict(row, idx)

        tr = trace_by_req.get(str(row.get("trace_id") or "")) or trace_by_conv.get(case_id)
        candidates = extract_retrieval_docs(tr, stage="before_rerank") if tr is not None else []
        if not candidates and tr is not None:
            candidates = extract_retrieval_docs(tr, stage="raw_vector")

        new_row = json.loads(json.dumps(row, ensure_ascii=False))
        s3_map = new_row.setdefault("stage3_rerankers", {})
        for rr in rerankers:
            rr_res: RerankResult = await rr.rerank(case.query, candidates, top_k=top_k)
            rr_metrics = compute_ranking_metrics(
                rr_res.docs,
                case,
                top_k=top_k,
                negative_score_threshold=negative_score_threshold,
            )
            s3_map[rr.name] = {
                "reranker": rr.name,
                "model": rr_res.model,
                "reranked": rr_res.reranked,
                "latency_ms": rr_res.latency_ms,
                "input_tokens": rr_res.input_tokens,
                "output_tokens": rr_res.output_tokens,
                "estimated_cost_usd": rr_res.estimated_cost_usd,
                "filtered_out_count": len(rr_res.filtered_out),
                "error": rr_res.error,
                "extra": rr_res.extra,
                "metrics": rr_metrics,
                "top_docs": [_compact_doc_preview(d) for d in rr_res.docs[:top_k]],
            }

        new_row["diagnosis"] = _diagnose_case(
            case,
            new_row["stage1_raw"]["metrics"],
            new_row["stage2_rewrite"]["metrics"],
            s3_map,
        )
        updated_cases.append(new_row)
        if progress_cb is not None:
            progress_cb(idx + 1, total, case_id)

    reranker_order = list(report.get("reranker_order") or [])
    for rr in rerankers:
        if rr.name not in reranker_order:
            reranker_order.append(rr.name)

    elapsed_s = round(float(report.get("elapsed_s") or 0.0) + (time.monotonic() - t0), 2)
    return aggregate_rag_report(
        updated_cases,
        suite_name=str(report.get("suite_name") or "rag_suite"),
        suite_description=str(report.get("suite_description") or ""),
        top_k=top_k,
        recall_k=recall_k,
        reranker_order=reranker_order,
        elapsed_s=elapsed_s,
    )
