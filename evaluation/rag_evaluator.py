"""Compatibility re-exports of pure RAG retrieval metrics from `bench.metrics`.

The legacy Step 2 batch RAG runner (`RAGEvaluator` / `augment_rag_report_with_rerankers`)
was superseded by `bench/cli.py` and removed in B6-b.
"""
from __future__ import annotations

from bench.metrics import (
    _EVIDENCE_NORM_RE,
    RAGCase,
    _aggregate_stage_metrics,
    _build_target_lookup,
    _dedupe_docs,
    _mean,
    _normalize_evidence_text,
    _percentile,
    compute_evidence_coverage,
    compute_ranking_metrics,
    compute_topk_evidence_recall,
    kb_explicit_doc_hash,
    kb_title_doc_hash,
    load_rag_suite,
    match_doc_target,
)

__all__ = [
    "RAGCase",
    "compute_evidence_coverage",
    "compute_ranking_metrics",
    "compute_topk_evidence_recall",
    "kb_explicit_doc_hash",
    "kb_title_doc_hash",
    "load_rag_suite",
    "match_doc_target",
    "_EVIDENCE_NORM_RE",
    "_aggregate_stage_metrics",
    "_build_target_lookup",
    "_dedupe_docs",
    "_mean",
    "_normalize_evidence_text",
    "_percentile",
]
