"""Pure RAG retrieval metrics, suite loader, and candidate deduplication helpers for bench/."""
from __future__ import annotations

import difflib
import hashlib
import json
import math
import pathlib
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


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


def saved_case_ids(before: Sequence[Dict[str, Any]], after: Sequence[Dict[str, Any]]) -> List[str]:
    """Find positive cases newly in Top-1/3 or with MRR improved by at least 0.25."""
    baseline = {row["case_id"]: row["metrics"] for row in before if not row["is_negative"]}
    saved = []
    for row in after:
        previous = baseline.get(row["case_id"])
        if row["is_negative"] or previous is None:
            continue
        metrics = row["metrics"]
        if (
            any(metrics[key] > previous[key] for key in ("hit_at_1", "hit_at_3"))
            or metrics["mrr"] - previous["mrr"] >= 0.25
        ):
            saved.append(row["case_id"])
    return saved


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


def dedupe_parent_candidates(docs: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    unique = {}
    for doc in docs:
        parent = doc.get("parent_id")
        key = ("parent", parent) if parent else ("chunk", doc.get("document_id"), doc.get("chunk"))
        unique.setdefault(key, doc)
    return list(unique.values())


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


def load_rag_suite(path: pathlib.Path | str) -> Tuple[str, str, List[RAGCase]]:
    """加载版本化 RAG 金标测试集 JSON。"""
    p = pathlib.Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    suite_name = str(raw.get("suite_name") or p.stem)
    suite_desc = str(raw.get("description") or "")
    cases = [RAGCase.from_dict(item, idx) for idx, item in enumerate(raw.get("cases") or [])]
    return suite_name, suite_desc, cases
