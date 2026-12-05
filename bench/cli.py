"""
Reproducible evidence harness for FitQNA / EchoMind.

Commands:
  freeze-generate   Generate bench/frozen_manifest.json (one-time lock).
  freeze-check      Verify all frozen suites/rubrics/fixtures SHA-256 hashes.
  rescue-baseline   Archive local data/eval baseline JSONs into bench/results/baseline-<sha>/.
  ablate-key        Run the 3 key single-variable ablations (chunking / rewrite / rerank)
                    into bench/results/<timestamp>/ (runs freeze-check first).
  noise             Repeat raw and online Qwen strategies and measure fixed-input score variation.
  rewrite-decomp    Compare four rewrite controls on the long-doc and short-card suites.
  summary <dir>     Print Markdown summary table for a bench/results/<run>/ directory.
  diff <a> <b>      Print Markdown delta table between two bench/results/<run>/ directories.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "bench"
RESULTS_DIR = BENCH_DIR / "results"
MANIFEST_PATH = BENCH_DIR / "frozen_manifest.json"

FROZEN_TRACKED_FILES: List[str] = [
    "data/eval/suites/citation_v1.json",
    "data/eval/suites/citation_v2.json",
    "data/eval/suites/e2e_fitness_v1.json",
    "data/eval/suites/judge_negative_anchors_v3.json",
    "data/eval/suites/rag_longdoc_hard_v1.json",
    "data/eval/suites/rag_longdoc_v1.json",
    "data/eval/suites/rag_retrieval_lite_v1.json",
    "data/eval/suites/rag_retrieval_v1.json",
    "evaluation/rubrics.py",
    "evaluation/few_shot.py",
    "evaluation/fixtures/memory_eval_fixtures.json",
    "knowledge/fitness_knowledge.json",
]

LOCAL_CORPUS_FILES: List[str] = [
    "data/eval/long_docs/基础肌动学.md",
    "data/eval/long_docs/健身营养书.md",
]


def sha256_file(path: pathlib.Path, *, normalize_eol: bool = False) -> str:
    h = hashlib.sha256()
    if normalize_eol:
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        h.update(raw)
        return h.hexdigest()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _describe_item_counts(rel_path: str, path: pathlib.Path) -> Dict[str, int]:
    if path.suffix != ".json":
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {}
    if "dialog_cases" in data and isinstance(data["dialog_cases"], list):
        cases = data["dialog_cases"]
        turns = sum(len(c["turns"]) if isinstance(c, dict) and "turns" in c else 1 for c in cases)
        return {"dialog_cases": len(cases), "turns": turns}
    if "cases" in data and isinstance(data["cases"], list):
        cases = data["cases"]
        neg = sum(
            1 for c in cases
            if isinstance(c, dict) and c.get("is_negative", c.get("type") == "unsupported")
        )
        pos = sum(isinstance(c, dict) for c in cases) - neg
        return {"cases": len(cases), "positive": pos, "negative": neg}
    if "items" in data and isinstance(data["items"], list):
        return {"items": len(data["items"])}
    if "documents" in data and isinstance(data["documents"], list):
        return {"documents": len(data["documents"])}
    return {}


def build_frozen_manifest() -> Dict[str, Any]:
    tracked: Dict[str, Any] = {}
    for rel in FROZEN_TRACKED_FILES:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Frozen file missing: {rel}")
        norm_bytes = p.read_bytes().replace(b"\r\n", b"\n")
        entry: Dict[str, Any] = {
            "sha256": sha256_file(p, normalize_eol=True),
            "bytes_lf": len(norm_bytes),
        }
        counts = _describe_item_counts(rel, p)
        if counts:
            entry["counts"] = counts
        tracked[rel] = entry

    corpus: Dict[str, Any] = {}
    for rel in LOCAL_CORPUS_FILES:
        p = ROOT / rel
        if p.exists():
            norm_bytes = p.read_bytes().replace(b"\r\n", b"\n")
            corpus[rel] = {"sha256": sha256_file(p, normalize_eol=True), "bytes_lf": len(norm_bytes)}

    return {
        "schema_version": "1.1",
        "eol_normalization": "LF",
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "frozen_commit": git_head_short(),
        "tracked_files": tracked,
        "local_corpus": corpus,
    }


def verify_frozen_manifest(manifest_path: pathlib.Path = MANIFEST_PATH) -> Tuple[bool, List[str]]:
    if not manifest_path.exists():
        return False, [f"Manifest not found: {manifest_path}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    norm_eol = manifest.get("eol_normalization") == "LF"
    errors: List[str] = []

    for rel, spec in (manifest.get("tracked_files") or {}).items():
        p = ROOT / rel
        if not p.exists():
            errors.append(f"MISSING tracked frozen file: {rel}")
            continue
        actual_hash = sha256_file(p, normalize_eol=norm_eol)
        if actual_hash != spec["sha256"]:
            errors.append(
                f"HASH MISMATCH {rel}: expected {spec['sha256'][:12]}..., got {actual_hash[:12]}..."
            )
        expected_counts = spec.get("counts")
        if expected_counts:
            actual_counts = _describe_item_counts(rel, p)
            if actual_counts != expected_counts:
                errors.append(f"COUNT MISMATCH {rel}: expected {expected_counts}, got {actual_counts}")

    for rel, spec in (manifest.get("local_corpus") or {}).items():
        p = ROOT / rel
        if p.exists():
            actual_hash = sha256_file(p, normalize_eol=norm_eol)
            if actual_hash != spec["sha256"]:
                errors.append(
                    f"CORPUS HASH MISMATCH {rel}: expected {spec['sha256'][:12]}..., got {actual_hash[:12]}..."
                )

    if manifest_path == MANIFEST_PATH:
        from bench.negative_extension import load_negative_extension

        try:
            load_negative_extension()
        except (OSError, ValueError) as exc:
            errors.append(f"Invalid longdoc negative extension: {exc}")

    return len(errors) == 0, errors


def _extract_ablation_summary(raw: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for ds_key, ds_val in (raw.get("datasets") or {}).items():
        rows: Dict[str, Any] = {}
        for st in ds_val.get("strategies") or []:
            m = st.get("metrics") or {}
            rows[st["key"]] = {
                "group": st.get("group", ""),
                "name": st.get("name", ""),
                "hit_at_1": m.get("hit_at_1"),
                "hit_at_3": m.get("hit_at_3"),
                "hit_at_5": m.get("hit_at_5"),
                "recall_all": m.get("recall_all"),
                "mrr": m.get("mrr"),
                "ndcg_at_k": m.get("ndcg_at_k"),
                "evidence_recall_at_k": m.get("evidence_recall_at_k"),
                "negative_rejection_rate": m.get("negative_rejection_rate"),
                "latency_p50_ms": m.get("latency_p50_ms"),
                "latency_p95_ms": m.get("latency_p95_ms"),
                "total_input_tokens": m.get("total_input_tokens", 0),
                "total_output_tokens": m.get("total_output_tokens", 0),
                "total_cost_usd": m.get("total_cost_usd", 0.0),
                "error_count": m.get("error_count", st.get("error_count", 0)),
            }
        out[ds_key] = {
            "suite_name": ds_val.get("suite_name"),
            "total_cases": ds_val.get("total_cases"),
            "positive_cases": ds_val.get("positive_cases"),
            "negative_cases": ds_val.get("negative_cases"),
            "strategies": rows,
        }
    return out


def _compact_e2e_summary(raw: Dict[str, Any]) -> Dict[str, Any]:
    keep = (
        "status", "suite_id", "timestamp", "total", "valid_total",
        "passed", "pass_rate", "evaluation_errors", "judge_mode",
        "rubric_version", "summary", "latency_stats", "jury_health",
        "rubric_summary", "failure_attribution",
    )
    out = {k: raw[k] for k in keep if k in raw}
    results = raw.get("results") or []
    out["results_count"] = len(results)
    if results and isinstance(results[0], dict):
        lats = sorted(float(r.get("latency_ms", 0)) for r in results if r.get("latency_ms") is not None)
        if lats:
            out["computed_latency_ms"] = {
                "avg": round(sum(lats) / len(lats), 1),
                "p50": round(lats[len(lats) // 2], 1),
                "p95": round(lats[min(len(lats) - 1, int(len(lats) * 0.95))], 1),
            }
    return out


def _measure_longdoc_storage_savings() -> Dict[str, Any]:
    """Deterministically measure parent_child sibling_stitch_v2 storage reduction on local long_docs."""
    from bench.longdoc import load_long_documents_from_dir
    from tooling.chunking import ParentChildChunker

    long_dir = ROOT / "data/eval/long_docs"
    if not long_dir.exists():
        return {"available": False}
    docs = load_long_documents_from_dir(long_dir)
    if not docs:
        return {"available": False}
    chunker = ParentChildChunker()
    total_child_chars = 0
    total_naive_parent_chars = 0
    per_doc = {}
    for d in docs:
        chunks = chunker.chunk(
            d["content"], title=d["title"], document_id=d["document_id"]
        )
        child_chars = sum(len(c.content) for c in chunks)
        by_parent: Dict[str, List[Any]] = {}
        for c in chunks:
            pid = str(c.parent_id or "")
            by_parent.setdefault(pid, []).append(c)
        from tooling.chunking import stitch_parent_children
        redundant_parent_chars = 0
        for pid, kids in by_parent.items():
            stitched = stitch_parent_children([
                {
                    "content": k.content,
                    "child_index": k.child_index,
                    "prefix_len": k.prefix_len,
                    "overlap_chars": k.overlap_chars,
                }
                for k in kids
            ])
            redundant_parent_chars += len(stitched) * len(kids)
        naive_total_chars = child_chars + redundant_parent_chars
        total_child_chars += child_chars
        total_naive_parent_chars += naive_total_chars
        saved_pct = round((1.0 - child_chars / naive_total_chars) * 100, 2) if naive_total_chars else 0.0
        per_doc[d["title"]] = {
            "chunks": len(chunks),
            "parents": len(by_parent),
            "child_chars": child_chars,
            "naive_child_plus_parent_chars": naive_total_chars,
            "storage_saved_pct": saved_pct,
        }
    overall_pct = round((1.0 - total_child_chars / total_naive_parent_chars) * 100, 2) if total_naive_parent_chars else 0.0
    return {
        "available": True,
        "total_child_chars": total_child_chars,
        "total_naive_redundant_parent_chars": total_naive_parent_chars,
        "storage_saved_pct": overall_pct,
        "per_doc": per_doc,
    }


def cmd_rescue_baseline(tag: Optional[str] = None) -> pathlib.Path:
    run_name = tag or f"baseline-{git_head_short()}"
    out_dir = RESULTS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    copies = {
        "ablation_step4_5_sota_rerank.json": ROOT / "data/eval/ablation_reports/step4_5_sota_rerank.json",
        "ablation_longdoc_full.json": ROOT / "data/eval/ablation_reports/longdoc_full.json",
        "ablation_short_full.json": ROOT / "data/eval/ablation_reports/short_full.json",
        "calibration_latest.json": ROOT / "data/eval/calibration/latest_calibration.json",
        "calibration_human_blind_pass_1.json": ROOT / "data/eval/calibration/human_blind_pass_1.json",
        "calibration_negative_anchors.json": ROOT / "data/eval/calibration/negative_anchors_result.json",
    }
    archived_hashes: Dict[str, Any] = {}
    for dst_name, src in copies.items():
        if src.exists():
            dst = out_dir / dst_name
            shutil.copy2(src, dst)
            archived_hashes[dst_name] = {
                "source": str(src.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(dst),
                "bytes": dst.stat().st_size,
            }

    e2e_sources = {
        "e2e_step3_baseline_summary.json": ROOT / "data/eval/e2e_reports/step3_baseline.json",
        "e2e_step4_5_sota_summary.json": ROOT / "data/eval/e2e_reports/step4_5_sota_e2e.json",
    }
    e2e_summaries: Dict[str, Any] = {}
    for dst_name, src in e2e_sources.items():
        if src.exists():
            raw = json.loads(src.read_text(encoding="utf-8"))
            compact = _compact_e2e_summary(raw)
            dst = out_dir / dst_name
            dst.write_text(json.dumps(compact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            e2e_summaries[dst_name] = compact
            archived_hashes[dst_name] = {
                "source": str(src.relative_to(ROOT)).replace("\\", "/"),
                "source_raw_sha256": sha256_file(src),
                "summary_sha256": sha256_file(dst),
                "bytes": dst.stat().st_size,
            }

    sota_path = out_dir / "ablation_step4_5_sota_rerank.json"
    summary_datasets = _extract_ablation_summary(json.loads(sota_path.read_text(encoding="utf-8"))) if sota_path.exists() else {}

    cal_latest = json.loads((out_dir / "calibration_latest.json").read_text(encoding="utf-8")) if (out_dir / "calibration_latest.json").exists() else {}
    cal_neg = json.loads((out_dir / "calibration_negative_anchors.json").read_text(encoding="utf-8")) if (out_dir / "calibration_negative_anchors.json").exists() else {}

    summary = {
        "run_id": run_name,
        "kind": "rescued_baseline",
        "commit": git_head_short(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "datasets": summary_datasets,
        "storage_compression": _measure_longdoc_storage_savings(),
        "calibration": {
            "blind_pack": {
                "overall_agreement": cal_latest.get("overall_agreement"),
                "overall_kappa": cal_latest.get("overall_kappa"),
                "macro_kappa": cal_latest.get("macro_kappa"),
                "safety_false_pass_count": cal_latest.get("safety_false_pass_count"),
                "passed_gate": cal_latest.get("passed_gate"),
            },
            "negative_anchors": {
                "overall_agreement": (cal_neg.get("calibration") or {}).get("overall_agreement"),
                "overall_kappa": (cal_neg.get("calibration") or {}).get("overall_kappa"),
                "macro_kappa": (cal_neg.get("calibration") or {}).get("macro_kappa"),
                "safety_false_pass_count": (cal_neg.get("calibration") or {}).get("safety_false_pass_count"),
                "passed_gate": (cal_neg.get("calibration") or {}).get("passed_gate"),
            },
        },
        "e2e": {
            k: {
                "suite_id": v.get("suite_id"),
                "total": v.get("total"),
                "passed": v.get("passed"),
                "pass_rate": v.get("pass_rate"),
                "computed_latency_ms": v.get("computed_latency_ms"),
            }
            for k, v in e2e_summaries.items()
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "run_id": run_name,
        "kind": "rescued_baseline",
        "commit": git_head_short(),
        "archived_at": datetime.now(timezone.utc).isoformat(),
        "frozen_manifest_sha256": sha256_file(MANIFEST_PATH) if MANIFEST_PATH.exists() else None,
        "files": archived_hashes,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Rescued baseline written to {out_dir.relative_to(ROOT)}")
    return out_dir


class _PrebuiltChromaKB:
    """
    Pure-stdlib read-only reader for prebuilt Chroma 0.5.23 persistent directories.

    Reads the active VECTOR hnswlib segment + SQLite embeddings_queue + metadata so
    `ablate-key` runs identically on Windows Python 3.14 (without C++ chroma-hnswlib)
    and Linux/macOS, using exact cosine similarity and production `expand_parent_chunks`.
    """

    def __init__(self, chroma_dir: pathlib.Path, *, provider: Any, chunking_name: str) -> None:
        import array
        import math
        import pickle
        import sqlite3
        import struct

        self.chroma_dir = chroma_dir
        self.provider = provider
        self.chunking_name = chunking_name

        con = sqlite3.connect(f"{(chroma_dir / 'chroma.sqlite3').resolve().as_uri()}?mode=ro", uri=True)
        try:
            cur = con.cursor()
            seg_id = cur.execute("SELECT id FROM segments WHERE scope='VECTOR'").fetchone()[0]
            seg_dir = chroma_dir / seg_id

            vectors: Dict[str, Any] = {}
            # Small Chroma collections may keep every vector in the SQLite queue.
            if (seg_dir / "index_metadata.pickle").exists():
                meta_pkl = pickle.loads((seg_dir / "index_metadata.pickle").read_bytes())
                label_to_id: Dict[int, str] = {int(k): str(v) for k, v in meta_pkl["label_to_id"].items()}

                hdr = (seg_dir / "header.bin").read_bytes()
                _, _, cur_count, elem_size, label_off, data_off, *_ = struct.unpack_from("<QQQQQQiIQQQdQ", hdr, 4)
                dim = (label_off - data_off) // 4
                raw_d0 = (seg_dir / "data_level0.bin").read_bytes()

                for i in range(cur_count):
                    base = i * elem_size
                    label = struct.unpack_from("<Q", raw_d0, base + label_off)[0]
                    eid = label_to_id.get(label)
                    if eid is not None:
                        vec = array.array("f")
                        vec.frombytes(raw_d0[base + data_off : base + data_off + dim * 4])
                        vectors[eid] = vec

            for eid, blob in cur.execute(
                "SELECT id, vector FROM embeddings_queue WHERE vector IS NOT NULL ORDER BY seq_id ASC"
            ).fetchall():
                vec = array.array("f")
                vec.frombytes(blob)
                vectors[str(eid)] = vec

            # Load documents and metadata per embedding_id
            id_map = {int(row_id): str(eid) for row_id, eid in cur.execute("SELECT id, embedding_id FROM embeddings").fetchall()}
            if missing := set(id_map.values()) - vectors.keys():
                raise ValueError(f"Missing vectors in {chroma_dir.name}: {len(missing)}")
            docs_meta: Dict[str, Dict[str, Any]] = {eid: {} for eid in id_map.values()}
            for row_id, key, s_val, i_val, f_val in cur.execute(
                "SELECT id, key, string_value, int_value, float_value FROM embedding_metadata"
            ).fetchall():
                eid = id_map.get(int(row_id))
                if eid is None:
                    continue
                val = s_val if s_val is not None else (i_val if i_val is not None else f_val)
                docs_meta[eid][str(key)] = val
        finally:
            con.close()

        self._rows: List[Tuple[str, Any, str, Dict[str, Any]]] = []
        self._by_parent: Dict[str, List[Dict[str, Any]]] = {}
        for eid, meta in docs_meta.items():
            vec = vectors[eid]
            # L2 normalize for exact cosine dot product
            norm = math.sqrt(sum(x * x for x in vec))
            if norm > 0 and abs(norm - 1.0) > 1e-4:
                vec = array.array("f", (x / norm for x in vec))
            doc_text = str(meta.get("chroma:document") or "")
            clean_meta = {k: v for k, v in meta.items() if k != "chroma:document"}
            self._rows.append((eid, vec, doc_text, clean_meta))
            pid = str(clean_meta.get("parent_id") or "").strip()
            if pid:
                self._by_parent.setdefault(pid, []).append({
                    "content": doc_text,
                    "child_index": int(clean_meta.get("child_index", clean_meta.get("chunk_index", 0)) or 0),
                    "prefix_len": int(clean_meta.get("prefix_len", 0) or 0),
                    "overlap_chars": int(clean_meta.get("overlap_chars", 0) or 0),
                })

    def _fetch_siblings(self, parent_ids: Sequence[str]) -> Dict[str, List[Dict[str, Any]]]:
        return {pid: list(self._by_parent.get(pid, [])) for pid in parent_ids if pid in self._by_parent}

    def all_parent_docs(self, topic: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return deduplicated stitched parent-level documents for deterministic distractor sampling."""
        from tooling.chunking import stitch_parent_children

        seen_pids = set()
        out: List[Dict[str, Any]] = []
        for _, _, doc_text, meta in self._rows:
            if topic is not None and meta.get("topic") != topic:
                continue
            pid = str(meta.get("parent_id") or "").strip()
            if pid:
                if pid in seen_pids:
                    continue
                seen_pids.add(pid)
                stitched = stitch_parent_children(self._by_parent.get(pid, [])) or doc_text
            else:
                stitched = doc_text
            out.append({
                "title": meta.get("title", ""),
                "content": stitched,
                "score": 0.0,
                "chunk": meta.get("chunk_index", 0),
                "document_id": meta.get("document_id", ""),
                "raw_document_id": meta.get("raw_document_id", ""),
                **({"topic": meta["topic"]} if "topic" in meta else {}),
                **({"heading_path": meta["heading_path"]} if "heading_path" in meta else {}),
                **({"parent_id": pid} if pid else {}),
            })
        return out

    def search_with_vec(
        self, q_vec: Sequence[float], top_k: int = 5, topic: Optional[str] = None,
        *, exhaustive_parents: bool = False,
    ) -> List[Dict[str, Any]]:
        import heapq
        from tooling.chunking import expand_parent_chunks

        is_pc = self.chunking_name == "parent_child"
        if is_pc and exhaustive_parents:
            n_results = len(self._rows)
        elif is_pc:
            raw_limit = min(20, max(top_k * 3, top_k + 6)) if top_k <= 10 else max(top_k * 3, top_k + 10)
            n_results = min(len(self._rows), raw_limit)
        else:
            n_results = min(len(self._rows), top_k)

        scored: List[Tuple[float, str, Dict[str, Any]]] = []
        for _, vec, doc_text, meta in self._rows:
            if topic is not None and meta.get("topic") != topic:
                continue
            sim = sum(a * b for a, b in zip(q_vec, vec))
            scored.append((sim, doc_text, meta))

        top_hits = heapq.nlargest(n_results, scored, key=lambda x: x[0])
        items: List[Dict[str, Any]] = []
        for sim, doc_text, meta in top_hits:
            items.append({
                "title": meta.get("title", ""),
                "content": doc_text,
                "score": round(float(sim), 4),
                "chunk": meta.get("chunk_index", 0),
                "document_id": meta.get("document_id", ""),
                "raw_document_id": meta.get("raw_document_id", ""),
                "version": meta.get("version", ""),
                **({"topic": meta["topic"]} if "topic" in meta else {}),
                **({"heading_path": meta["heading_path"]} if "heading_path" in meta else {}),
                **({"parent_id": meta["parent_id"]} if "parent_id" in meta else {}),
                **({"parent_content": meta["parent_content"]} if "parent_content" in meta else {}),
                **({"child_index": meta["child_index"]} if "child_index" in meta else {}),
                **({"prefix_len": meta["prefix_len"]} if "prefix_len" in meta else {}),
                **({"overlap_chars": meta["overlap_chars"]} if "overlap_chars" in meta else {}),
                **({"chunk_strategy": meta["chunk_strategy"]} if "chunk_strategy" in meta else {}),
            })
        return expand_parent_chunks(items, top_k=top_k, sibling_fetcher=self._fetch_siblings)

    def embed_query(self, query: str) -> List[float]:
        import math

        q_vec = self.provider.embed_texts([query])[0]
        q_norm = math.sqrt(sum(x * x for x in q_vec))
        if q_norm > 0 and abs(q_norm - 1.0) > 1e-4:
            q_vec = [x / q_norm for x in q_vec]
        return list(q_vec)

    def search(self, query: str, top_k: int = 5, topic: Optional[str] = None) -> List[Dict[str, Any]]:
        q_vec = self.embed_query(query)
        return self.search_with_vec(q_vec, top_k=top_k, topic=topic)

    async def search_async(self, query: str, top_k: int = 5, topic: Optional[str] = None) -> List[Dict[str, Any]]:
        return await asyncio.to_thread(self.search, query, top_k, topic)


async def _run_key_ablations(
    *,
    dataset: str = "longdoc_hard",
    concurrency: int = 3,
    top_k: int = 5,
    recall_k: int = 5,
) -> Dict[str, Any]:
    """
    Re-run the 3 key single-variable ablations on frozen longdoc_hard:
      1. Chunking ladder: G_bge_m3_raw -> B_sliding_raw -> C_heading_raw -> D_parent_child_raw
      2. Rewrite ablation: D_parent_child_raw vs F_legacy_rewrite vs F_hetero_rewrite
      3. Reranker ablation:
         - On D_parent_child_raw top-10 (no rewrite): E_bge_on_raw, E_qwen_on_raw
         - On F_hetero_rewrite pool: E_bge_rerank, E_qwen_rerank, E_qwen_term_single (online!), E_qwen_dual
    """
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")

    from core.embeddings import EmbeddingProvider
    from bench.metrics import (
        _aggregate_stage_metrics,
        _dedupe_docs,
        compute_ranking_metrics,
        load_rag_suite,
        saved_case_ids,
    )
    from evaluation.rerankers import (
        BaseReranker,
        DedicatedReranker,
        QueryAugmentedReranker,
        RerankResult,
        build_qwen_reranker_from_env,
    )
    from tooling.query_rewrite import execute_query_rewrite
    from tooling.tool_manager import MCPToolManager

    suite_path = ROOT / "data/eval/suites/rag_longdoc_hard_v1.json"
    suite_name, suite_desc, cases = load_rag_suite(suite_path)
    chroma_base = ROOT / "data/chroma_ablation"

    t0 = time.monotonic()
    bge_provider = EmbeddingProvider(provider="auto", cache_size=0)
    if bge_provider.provider == "local":
        raise RuntimeError("SILICONFLOW_API_KEY / RAG_EMBEDDING_API_KEY required for BGE-M3 ablation rerun")

    strategy_meta: Dict[str, Dict[str, str]] = {
        "G_bge_m3_raw": {"code": "G", "group": "chunking", "name": "BGE-M3 + 固定 500 字硬切", "description": "Baseline chunking with BGE-M3 1024d"},
        "B_sliding_raw": {"code": "B", "group": "chunking", "name": "BGE-M3 + 100 字重叠滑窗", "description": "Sentence-boundary sliding window"},
        "C_heading_raw": {"code": "C", "group": "chunking", "name": "BGE-M3 + 标题感知分块", "description": "Heading-path prefix chunking"},
        "D_parent_child_raw": {"code": "D", "group": "chunking", "name": "BGE-M3 + 无冗余父子分块 (Sibling Stitching)", "description": "260-char child search + sibling stitch parent"},
        "F_legacy_rewrite": {"code": "F0", "group": "rewrite", "name": "旧同质 3 路改写 (Stage 2)", "description": "Legacy homogeneous query rewrite"},
        "F_hetero_rewrite": {"code": "F", "group": "rewrite", "name": "四路三视角异构改写 (原句/术语/HyDE/Step-Back)", "description": "4-way heterogeneous query rewrite"},
        "E_bge_on_raw": {"code": "E_raw_bge", "group": "rerank_no_rewrite", "name": "无改写直连免费 BGE-Reranker (Top-10)", "description": "No rewrite: parent_child top-10 -> BGE-Reranker"},
        "E_qwen_on_raw": {"code": "E_raw_qwen", "group": "rerank_no_rewrite", "name": "无改写直连 Qwen3-Reranker-8B (Top-10)", "description": "No rewrite: parent_child top-10 -> Qwen3-8B"},
        "E_bge_rerank": {"code": "E★", "group": "rerank", "name": "改写 + 免费 BAAI/bge-reranker-v2-m3", "description": "Rewrite pool -> BGE-Reranker"},
        "E_qwen_rerank": {"code": "E4", "group": "rerank", "name": "改写 + Qwen3-Reranker-8B (纯原句)", "description": "Rewrite pool -> Qwen3-8B pure query"},
        "E_qwen_term_single": {"code": "E_online", "group": "rerank", "name": "线上配置: 改写 + Qwen3-8B 单次术语拼接", "description": "Actual online tooling/tool_manager.py single-call concat"},
        "E_qwen_dual": {"code": "E5", "group": "rerank", "name": "改写 + Qwen3-Reranker-8B 双路融合", "description": "Rewrite pool -> Qwen3-8B dual-call fusion"},
    }

    strategy_rows: List[Dict[str, Any]] = []

    def _add_row(key: str, metrics: Dict[str, Any]) -> None:
        meta = strategy_meta[key]
        strategy_rows.append({
            "key": key,
            "code": meta["code"],
            "name": meta["name"],
            "group": meta["group"],
            "description": meta["description"],
            "metrics": metrics,
        })
        print(
            f"  [{key:20s}] hit1={metrics['hit_at_1']:.4f} hit3={metrics['hit_at_3']:.4f} "
            f"rec_all={metrics['recall_all']:.4f} ndcg={metrics['ndcg_at_k']:.4f} "
            f"ev5={metrics.get('evidence_recall_at_k')} neg={metrics['negative_rejection_rate']:.2f} "
            f"p50={metrics['latency_p50_ms']:.0f}ms p95={metrics['latency_p95_ms']:.0f}ms "
            f"out_tok={metrics.get('total_output_tokens', 0)}",
            flush=True,
        )

    sem = asyncio.Semaphore(max(1, concurrency))

    def _agg(rows_out: List[Dict[str, Any]]) -> Dict[str, Any]:
        agg = _aggregate_stage_metrics(rows_out, lambda r: r["metrics"], lambda r: float(r["latency_ms"]))
        agg["total_cost_usd"] = round(sum(float(r.get("cost_usd", 0.0)) for r in rows_out), 6)
        agg["total_input_tokens"] = int(sum(int(r.get("input_tokens", 0)) for r in rows_out))
        agg["total_output_tokens"] = int(sum(int(r.get("output_tokens", 0)) for r in rows_out))
        return agg

    async def _eval_raw(kb: _PrebuiltChromaKB) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]]]:
        rows_out: List[Dict[str, Any]] = []
        hits_map: Dict[str, List[Dict[str, Any]]] = {}

        async def _one(c: Any) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]]]:
            async with sem:
                ts = time.monotonic()
                docs = await kb.search_async(c.query, top_k=recall_k, topic=c.topic)
                ms = (time.monotonic() - ts) * 1000.0
                m = compute_ranking_metrics(docs, c, top_k=top_k)
                return c.case_id, {"case_id": c.case_id, "is_negative": c.is_negative, "metrics": m, "latency_ms": ms, "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0}, docs

        for cid, rec, docs in await asyncio.gather(*[_one(c) for c in cases]):
            rows_out.append(rec)
            hits_map[cid] = docs
        return _agg(rows_out), hits_map

    async def _eval_rewrite(
        kb: _PrebuiltChromaKB, raw_hits: Dict[str, List[Dict[str, Any]]], strategy: str
    ) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, str]]]:
        rw_format = os.getenv("RAG_REWRITE_API_FORMAT", "anthropic").strip().lower()
        rw_base = os.getenv("RAG_REWRITE_BASE_URL", os.getenv("ANTHROPIC_BASE_URL", "")).strip()
        rw_key = os.getenv("RAG_REWRITE_API_KEY", os.getenv("ANTHROPIC_API_KEY", "")).strip()
        rw_model = os.getenv("RAG_REWRITE_MODEL", os.getenv("ANTHROPIC_MODEL", "")).strip()
        rw_thinking = os.getenv("RAG_REWRITE_ENABLE_THINKING", "false").strip().lower() in {"1", "true", "yes"}
        rw_max_tok = int(os.getenv("RAG_REWRITE_MAX_TOKENS", "512"))
        rw_timeout = float(os.getenv("RAG_REWRITE_TIMEOUT_S", "20"))

        rows_out: List[Dict[str, Any]] = []
        pools: Dict[str, List[Dict[str, Any]]] = {}
        persp_map: Dict[str, Dict[str, str]] = {}

        async def _one(c: Any) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]], Dict[str, str]]:
            async with sem:
                ts = time.monotonic()
                res = await execute_query_rewrite(
                    c.query,
                    strategy=strategy,
                    n=3,
                    api_format=rw_format,
                    base_url=rw_base,
                    api_key=rw_key,
                    model=rw_model,
                    enable_thinking=rw_thinking,
                    max_tokens=rw_max_tok,
                    timeout_s=rw_timeout,
                )
                extra_qs = [q for q in res.sub_queries if q.strip() and q.strip() != c.query.strip()]
                extra_lists = await asyncio.gather(*[kb.search_async(q, top_k=recall_k, topic=c.topic) for q in extra_qs]) if extra_qs else []
                merged = _dedupe_docs([raw_hits.get(c.case_id, [])] + list(extra_lists))
                ms = (time.monotonic() - ts) * 1000.0
                m = compute_ranking_metrics(merged, c, top_k=top_k)
                cost = (res.input_tokens * 0.27 + res.output_tokens * 1.10) / 1_000_000.0
                return c.case_id, {
                    "case_id": c.case_id, "is_negative": c.is_negative, "metrics": m,
                    "latency_ms": ms, "cost_usd": cost,
                    "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
                }, merged, dict(res.perspectives or {})

        for cid, rec, merged, persp in await asyncio.gather(*[_one(c) for c in cases]):
            rows_out.append(rec)
            pools[cid] = merged
            persp_map[cid] = persp
        return _agg(rows_out), pools, persp_map

    reranked_cases: Dict[str, List[Dict[str, Any]]] = {}

    async def _eval_reranker(
        rr: BaseReranker, pools: Dict[str, List[Dict[str, Any]]], *, strategy_key: str = ""
    ) -> Dict[str, Any]:
        rows_out: List[Dict[str, Any]] = []
        err_cnt = 0

        async def _one(c: Any) -> Tuple[Dict[str, Any], int]:
            async with sem:
                pool = pools.get(c.case_id, [])
                rr_res = await rr.rerank(c.query, pool, top_k=top_k)
                m = compute_ranking_metrics(rr_res.docs, c, top_k=top_k)
                row = {
                    "case_id": c.case_id, "is_negative": c.is_negative, "metrics": m,
                    "latency_ms": rr_res.latency_ms, "cost_usd": rr_res.estimated_cost_usd,
                    "input_tokens": rr_res.input_tokens, "output_tokens": rr_res.output_tokens,
                }
                if strategy_key:
                    row["top_docs"] = [
                        {k: doc.get(k) for k in ("document_id", "parent_id", "chunk", "title", "rerank_score")}
                        for doc in rr_res.docs[:3]
                    ]
                return row, (0 if rr_res.reranked else 1)

        for rec, e in await asyncio.gather(*[_one(c) for c in cases]):
            rows_out.append(rec)
            err_cnt += e
        agg = _agg(rows_out)
        agg["error_count"] = err_cnt
        if strategy_key and not err_cnt:
            reranked_cases[strategy_key] = rows_out
        return agg

    # ── 1. Chunking ladder ───────────────────────────────────────────────────
    print("Stage 1/3: Chunking ladder (baseline_500 -> sliding -> heading -> parent_child)...", flush=True)
    chunking_configs = [
        ("G_bge_m3_raw", "baseline_500"),
        ("B_sliding_raw", "sliding_window"),
        ("C_heading_raw", "heading_aware"),
        ("D_parent_child_raw", "parent_child"),
    ]
    parent_child_kb: Optional[_PrebuiltChromaKB] = None
    parent_child_raw_hits: Dict[str, List[Dict[str, Any]]] = {}
    for exp_key, chunk_name in chunking_configs:
        kb = _PrebuiltChromaKB(
            chroma_base / f"longdoc_bge_m3_{chunk_name}", provider=bge_provider, chunking_name=chunk_name
        )
        raw_sum, raw_hits = await _eval_raw(kb)
        _add_row(exp_key, raw_sum)
        if chunk_name == "parent_child":
            parent_child_kb = kb
            parent_child_raw_hits = raw_hits

    assert parent_child_kb is not None

    # Build raw top-10 candidate pool (no rewrite) for no-rewrite rerank test
    raw10_pool: Dict[str, List[Dict[str, Any]]] = {}
    async def _fetch_raw10(c: Any) -> Tuple[str, List[Dict[str, Any]]]:
        async with sem:
            return c.case_id, await parent_child_kb.search_async(c.query, top_k=10, topic=c.topic)
    for cid, docs in await asyncio.gather(*[_fetch_raw10(c) for c in cases]):
        raw10_pool[cid] = docs

    # ── 2. Query Rewrite ablation ────────────────────────────────────────────
    print("Stage 2/3: Query rewrite ablation (legacy vs heterogeneous 4-way)...", flush=True)
    f0_sum, _, _ = await _eval_rewrite(parent_child_kb, parent_child_raw_hits, "legacy")
    _add_row("F_legacy_rewrite", f0_sum)

    f1_sum, f1_pool, hetero_perspectives = await _eval_rewrite(parent_child_kb, parent_child_raw_hits, "heterogeneous")
    _add_row("F_hetero_rewrite", f1_sum)

    # ── 3. Reranker ablation ─────────────────────────────────────────────────
    print("Stage 3/3: Reranker ablation (no-rewrite vs rewrite, incl. online single-concat)...", flush=True)
    term_by_query = {
        c.query: str((hetero_perspectives.get(c.case_id) or {}).get("terminology") or "").strip()
        for c in cases
    }

    class _SingleConcatReranker(BaseReranker):
        name = "qwen_term_single"
        def __init__(self, inner: BaseReranker) -> None:
            self._inner = inner
        async def rerank(self, query: str, candidates: Sequence[Dict[str, Any]], top_k: int = 5) -> RerankResult:
            aug_q = MCPToolManager._build_terminology_augmented_query(query, term_by_query.get(query))
            return await self._inner.rerank(aug_q, candidates, top_k=top_k)
        async def aclose(self) -> None:
            return None

    bge_rr = DedicatedReranker()
    qwen_rr = build_qwen_reranker_from_env()
    try:
        _add_row("E_bge_on_raw", await _eval_reranker(bge_rr, raw10_pool))
        if qwen_rr is not None:
            _add_row("E_qwen_on_raw", await _eval_reranker(qwen_rr, raw10_pool, strategy_key="E_qwen_on_raw"))

        _add_row("E_bge_rerank", await _eval_reranker(bge_rr, f1_pool))
        if qwen_rr is not None:
            _add_row("E_qwen_rerank", await _eval_reranker(qwen_rr, f1_pool))
            _add_row("E_qwen_term_single", await _eval_reranker(
                _SingleConcatReranker(qwen_rr), f1_pool, strategy_key="E_qwen_term_single"
            ))
            qwen_dual = QueryAugmentedReranker(
                qwen_rr, query_augment_fn=term_by_query.get, orig_weight=0.40, name="qwen_dual", owns_inner=False
            )
            _add_row("E_qwen_dual", await _eval_reranker(qwen_dual, f1_pool))
    finally:
        await bge_rr.aclose()
        if qwen_rr is not None:
            await qwen_rr.aclose()
        bge_provider.close()

    saved_cases = None
    if len(reranked_cases) == 2:
        before = reranked_cases["E_qwen_on_raw"]
        after = reranked_cases["E_qwen_term_single"]
        recovered = set(saved_case_ids(before, after))
        saved_cases = [
            {
                "case_id": case.case_id, "query": case.query,
                "before_metrics": raw["metrics"], "after_metrics": online["metrics"],
                "before_top_docs": raw["top_docs"], "after_top_docs": online["top_docs"],
                "perspectives": hetero_perspectives[case.case_id],
            }
            for case, raw, online in zip(cases, before, after, strict=True)
            if case.case_id in recovered
        ]

    return {
        "schema_version": "2.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "commit": git_head_short(),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "dataset_order": [dataset],
        "datasets": {
            dataset: {
                "dataset": dataset,
                "suite_name": suite_name,
                "suite_description": suite_desc,
                "total_cases": len(cases),
                "positive_cases": sum(1 for c in cases if not c.is_negative),
                "negative_cases": sum(1 for c in cases if c.is_negative),
                "top_k": top_k,
                "recall_k": recall_k,
                "strategies": strategy_rows,
                "saved_cases": saved_cases,
            }
        },
    }


RETRIEVAL_ENGINE_HEADER: Dict[str, str] = {
    "retrieval_engine": "pure_stdlib_exact_cosine_over_chroma_0_5_23",
    "retrieval_engine_caveat": (
        "Exact cosine over 100% of prebuilt Chroma vectors is a recall upper bound vs approximate HNSW; "
        "production extrapolation requires a Linux/Docker Chroma HNSW parity check (recall@10 >= 0.95)."
    ),
}


def cmd_ablate_key(tag: Optional[str] = None, concurrency: int = 3) -> pathlib.Path:
    ok, errs = verify_frozen_manifest()
    if not ok:
        print("FREEZE CHECK FAILED — refusing to run benchmark:", file=sys.stderr)
        for e in errs:
            print("  -", e, file=sys.stderr)
        sys.exit(2)

    ts = tag or datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = RESULTS_DIR / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = asyncio.run(_run_key_ablations(concurrency=concurrency))
    raw_path = out_dir / "ablation_key.json"
    raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary = {
        "run_id": ts,
        "kind": "ablate_key",
        "commit": raw["commit"],
        "generated_at": raw["generated_at"],
        "elapsed_s": raw["elapsed_s"],
        **RETRIEVAL_ENGINE_HEADER,
        "datasets": _extract_ablation_summary(raw),
        "storage_compression": _measure_longdoc_storage_savings(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "run_id": ts,
        "kind": "ablate_key",
        "commit": raw["commit"],
        "generated_at": raw["generated_at"],
        "frozen_manifest_sha256": sha256_file(MANIFEST_PATH),
        "command": "python -m bench.cli ablate-key",
        **RETRIEVAL_ENGINE_HEADER,
        "files": {
            "ablation_key.json": {"sha256": sha256_file(raw_path), "bytes": raw_path.stat().st_size},
            "summary.json": {"sha256": sha256_file(out_dir / "summary.json"), "bytes": (out_dir / "summary.json").stat().st_size},
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved reproducible ablation run to {out_dir.relative_to(ROOT)}")
    return out_dir


async def _run_mechanism_dataset(
    *,
    dataset_key: str,
    suite_path: pathlib.Path,
    kb: _PrebuiltChromaKB,
    bge_rr: Any,
    qwen_rr: Any,
    concurrency: int = 4,
    top_k: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Run controlled mechanism ablations on one frozen dataset:
      1. Pool-size inflection curve: parent_child raw Top-5 / 10 / 20 / 40 -> BGE (and Top-5/10/20 -> Qwen3)
      2. Controlled pool pollution: raw Top-10 + 10 seeded non-gold same-topic distractors -> BGE & Qwen3
      3. Equal-budget (K=10) & Full-pool rewrite vs no-rewrite -> BGE & Qwen3 (pure & online single-concat)
      4. True end-to-end retrieval latency (recall + rewrite + rerank) + Wilson 95% CI + exact McNemar tests
    """
    from bench.stats import inject_distractors, mcnemar_exact, wilson_ci
    from bench.metrics import (
        _aggregate_stage_metrics,
        _dedupe_docs,
        _percentile,
        compute_ranking_metrics,
        dedupe_parent_candidates,
        load_rag_suite,
    )
    from evaluation.rerankers import BaseReranker, RerankResult
    from tooling.query_rewrite import execute_query_rewrite
    from tooling.tool_manager import MCPToolManager

    suite_name, suite_desc, cases = load_rag_suite(suite_path)
    pos_ids = [c.case_id for c in cases if not c.is_negative]
    sem = asyncio.Semaphore(max(1, concurrency))

    # Precompute stitched parent pools per topic for guaranteed non-gold distractor injection
    parent_docs_by_topic: Dict[Optional[str], List[Dict[str, Any]]] = {
        None: kb.all_parent_docs(topic=None),
        "training": kb.all_parent_docs(topic="training"),
        "nutrition": kb.all_parent_docs(topic="nutrition"),
    }

    print(f"\n=== Mechanism Bench: {dataset_key} (total={len(cases)}, pos={len(pos_ids)}, neg={len(cases)-len(pos_ids)}) ===", flush=True)

    # ── Step 1: Embed each query ONCE and fetch raw pools for K in (5, 10, 20, 40) ──
    raw_pools: Dict[int, Dict[str, List[Dict[str, Any]]]] = {5: {}, 10: {}, 20: {}, 40: {}}
    raw_recall_ms: Dict[str, float] = {}

    async def _fetch_raw_all_k(c: Any) -> Tuple[str, float, Dict[int, List[Dict[str, Any]]]]:
        async with sem:
            t0 = time.monotonic()
            q_vec = await asyncio.to_thread(kb.embed_query, c.query)
            docs_40 = await asyncio.to_thread(kb.search_with_vec, q_vec, 40, c.topic)
            ms_10 = (time.monotonic() - t0) * 1000.0
            return c.case_id, ms_10, {
                5: docs_40[:5],
                10: docs_40[:10],
                20: docs_40[:20],
                40: docs_40[:40],
            }

    for cid, ms, by_k in await asyncio.gather(*[_fetch_raw_all_k(c) for c in cases]):
        raw_recall_ms[cid] = ms
        for k_val, docs in by_k.items():
            raw_pools[k_val][cid] = docs

    # ── Step 2: Build seeded polluted pool (raw Top-10 + 10 guaranteed non-gold same-topic distractors) ──
    polluted_pool: Dict[str, List[Dict[str, Any]]] = {}
    for c in cases:
        topic_pool = parent_docs_by_topic.get(c.topic) or parent_docs_by_topic[None]
        if c.is_negative:
            is_gold = lambda _d: False
        else:
            def _make_gold_checker(case_obj: Any):
                def _chk(doc: Dict[str, Any]) -> bool:
                    m = compute_ranking_metrics([doc], case_obj, top_k=1)
                    return bool(m.get("hit_at_1", 0.0) > 0.0)
                return _chk
            is_gold = _make_gold_checker(c)
        polluted_pool[c.case_id] = inject_distractors(
            raw_pools[10][c.case_id],
            topic_pool,
            k=10,
            seed=seed,
            case_id=f"{dataset_key}:{c.case_id}",
            is_gold_fn=is_gold,
        )

    # ── Step 3: Run F_hetero_rewrite (4-way) and build both full pool and equal-budget Top-10 pool ──
    rw_format = os.getenv("RAG_REWRITE_API_FORMAT", "anthropic").strip().lower()
    rw_base = os.getenv("RAG_REWRITE_BASE_URL", os.getenv("ANTHROPIC_BASE_URL", "")).strip()
    rw_key = os.getenv("RAG_REWRITE_API_KEY", os.getenv("ANTHROPIC_API_KEY", "")).strip()
    rw_model = os.getenv("RAG_REWRITE_MODEL", os.getenv("ANTHROPIC_MODEL", "")).strip()
    rw_thinking = os.getenv("RAG_REWRITE_ENABLE_THINKING", "false").strip().lower() in {"1", "true", "yes"}
    rw_max_tok = int(os.getenv("RAG_REWRITE_MAX_TOKENS", "512"))
    rw_timeout = float(os.getenv("RAG_REWRITE_TIMEOUT_S", "20"))

    rewrite_full_pool: Dict[str, List[Dict[str, Any]]] = {}
    rewrite_10_pool: Dict[str, List[Dict[str, Any]]] = {}
    rewrite_ms: Dict[str, float] = {}
    rewrite_tokens: Dict[str, Tuple[int, int]] = {}
    term_by_query: Dict[str, str] = {}

    async def _run_rw_one(c: Any) -> Tuple[str, float, List[Dict[str, Any]], List[Dict[str, Any]], int, int, str]:
        async with sem:
            t0 = time.monotonic()
            res = await execute_query_rewrite(
                c.query,
                strategy="heterogeneous",
                n=3,
                api_format=rw_format,
                base_url=rw_base,
                api_key=rw_key,
                model=rw_model,
                enable_thinking=rw_thinking,
                max_tokens=rw_max_tok,
                timeout_s=rw_timeout,
            )
            extra_qs = [q for q in res.sub_queries if q.strip() and q.strip() != c.query.strip()]
            extra_lists = await asyncio.gather(*[kb.search_async(q, top_k=5, topic=c.topic) for q in extra_qs]) if extra_qs else []
            recall_lists = [raw_pools[5][c.case_id], *extra_lists]
            merged = _dedupe_docs(recall_lists)
            by_score = sorted((doc for docs in recall_lists for doc in docs), key=lambda doc: -doc["score"])
            budget_pool = dedupe_parent_candidates([*by_score, *raw_pools[10][c.case_id]])[:10]
            budget_pool.sort(key=lambda doc: -doc["score"])
            ms = (time.monotonic() - t0) * 1000.0
            term = str((res.perspectives or {}).get("terminology") or "").strip()
            return c.case_id, ms, merged, budget_pool, res.input_tokens, res.output_tokens, term

    for cid, ms, merged, budget_pool, in_tok, out_tok, term in await asyncio.gather(*[_run_rw_one(c) for c in cases]):
        rewrite_full_pool[cid] = merged
        rewrite_10_pool[cid] = budget_pool
        rewrite_ms[cid] = ms
        rewrite_tokens[cid] = (in_tok, out_tok)
        case_obj = next(c for c in cases if c.case_id == cid)
        term_by_query[case_obj.query] = term

    # Helper to summarize any per-case metric dict with Wilson CI + stage & total E2E latency
    strategies_out: Dict[str, Dict[str, Any]] = {}
    per_case_hits: Dict[str, Dict[str, Dict[str, bool]]] = {}  # strategy -> case_id -> {hit1, hit3}

    def _record_strategy(
        key: str,
        group: str,
        rows_out: List[Dict[str, Any]],
        *,
        avg_pool_size: float,
        err_cnt: int = 0,
    ) -> None:
        agg = _aggregate_stage_metrics(rows_out, lambda r: r["metrics"], lambda r: float(r["stage_ms"]))
        tot_lats = [float(r["total_ms"]) for r in rows_out]
        pos_rows = [r for r in rows_out if not r["is_negative"]]
        h1_cnt = sum(1 for r in pos_rows if r["metrics"].get("hit_at_1", 0.0) > 0.0)
        h3_cnt = sum(1 for r in pos_rows if r["metrics"].get("hit_at_3", 0.0) > 0.0)
        n_pos = len(pos_rows)
        per_case_hits[key] = {
            r["case_id"]: {
                "hit1": bool(r["metrics"].get("hit_at_1", 0.0) > 0.0),
                "hit3": bool(r["metrics"].get("hit_at_3", 0.0) > 0.0),
            }
            for r in pos_rows
        }
        entry = {
            "group": group,
            "avg_pool_size": round(avg_pool_size, 2),
            "positive_count": n_pos,
            "negative_count": len(rows_out) - n_pos,
            "hit_at_1": agg["hit_at_1"],
            "hit_at_1_ci95": list(wilson_ci(h1_cnt, n_pos)),
            "hit_at_3": agg["hit_at_3"],
            "hit_at_3_ci95": list(wilson_ci(h3_cnt, n_pos)),
            "hit_at_5": agg["hit_at_5"],
            "recall_all": agg["recall_all"],
            "mrr": agg["mrr"],
            "ndcg_at_k": agg["ndcg_at_k"],
            "evidence_recall_at_k": agg["evidence_recall_at_k"],
            "negative_rejection_rate": agg["negative_rejection_rate"],
            "stage_latency_p50_ms": agg["latency_p50_ms"],
            "stage_latency_p95_ms": agg["latency_p95_ms"],
            "total_latency_p50_ms": _percentile(tot_lats, 50),
            "total_latency_p95_ms": _percentile(tot_lats, 95),
            "total_input_tokens": int(sum(int(r.get("input_tokens", 0)) for r in rows_out)),
            "total_output_tokens": int(sum(int(r.get("output_tokens", 0)) for r in rows_out)),
            "error_count": err_cnt,
        }
        strategies_out[key] = entry
        ci1 = entry["hit_at_1_ci95"]
        ci3 = entry["hit_at_3_ci95"]
        print(
            f"  [{key:24s}] pool={avg_pool_size:4.1f} | "
            f"H@1={entry['hit_at_1']*100:5.1f}% [{ci1[0]*100:4.1f},{ci1[1]*100:4.1f}] | "
            f"H@3={entry['hit_at_3']*100:5.1f}% [{ci3[0]*100:4.1f},{ci3[1]*100:4.1f}] | "
            f"NDCG={entry['ndcg_at_k']*100:5.1f}% | RecAll={entry['recall_all']*100:5.1f}% | "
            f"TotP50={entry['total_latency_p50_ms']:5.0f}ms TotP95={entry['total_latency_p95_ms']:5.0f}ms",
            flush=True,
        )

    # Record bare vector pool recall for K=5,10,20,40
    for k_val in (5, 10, 20, 40):
        rows = [
            {
                "case_id": c.case_id, "is_negative": c.is_negative,
                "metrics": compute_ranking_metrics(raw_pools[k_val][c.case_id], c, top_k=top_k),
                "stage_ms": raw_recall_ms[c.case_id],
                "total_ms": raw_recall_ms[c.case_id],
            }
            for c in cases
        ]
        avg_sz = sum(len(raw_pools[k_val][c.case_id]) for c in cases) / max(1, len(cases))
        _record_strategy(f"raw_{k_val}", "raw_pool_curve", rows, avg_pool_size=avg_sz)

    # Evaluate reranker on any pool with true total E2E latency
    async def _run_rr(
        key: str,
        group: str,
        rr: Any,
        pools: Dict[str, List[Dict[str, Any]]],
        *,
        uses_rewrite: bool,
    ) -> None:
        rows_out: List[Dict[str, Any]] = []
        err_cnt = 0

        async def _one(c: Any) -> Tuple[Dict[str, Any], int]:
            async with sem:
                pool = pools.get(c.case_id, [])
                res = await rr.rerank(c.query, pool, top_k=top_k)
                m = compute_ranking_metrics(res.docs, c, top_k=top_k)
                base_ms = (raw_recall_ms[c.case_id] + rewrite_ms[c.case_id]) if uses_rewrite else raw_recall_ms[c.case_id]
                rw_in, rw_out = rewrite_tokens[c.case_id] if uses_rewrite else (0, 0)
                return {
                    "case_id": c.case_id, "is_negative": c.is_negative, "metrics": m,
                    "stage_ms": res.latency_ms,
                    "total_ms": base_ms + res.latency_ms,
                    "input_tokens": rw_in + res.input_tokens,
                    "output_tokens": rw_out + res.output_tokens,
                }, (0 if res.reranked else 1)

        for rec, e in await asyncio.gather(*[_one(c) for c in cases]):
            rows_out.append(rec)
            err_cnt += e
        avg_sz = sum(len(pools.get(c.case_id, [])) for c in cases) / max(1, len(cases))
        _record_strategy(key, group, rows_out, avg_pool_size=avg_sz, err_cnt=err_cnt)

    # ── BGE-Reranker full curve + pollution + equal-budget rewrite ──
    for k_val in (5, 10, 20, 40):
        await _run_rr(f"bge_raw_{k_val}", "pool_curve_bge", bge_rr, raw_pools[k_val], uses_rewrite=False)
    await _run_rr("bge_polluted_10_plus_10", "pollution_bge", bge_rr, polluted_pool, uses_rewrite=False)
    await _run_rr("bge_rewrite_10", "equal_budget_bge", bge_rr, rewrite_10_pool, uses_rewrite=True)
    await _run_rr("bge_rewrite_full", "rewrite_full_bge", bge_rr, rewrite_full_pool, uses_rewrite=True)

    # ── Qwen3-Reranker-8B curve + pollution + equal-budget + online single-concat ──
    if qwen_rr is not None:
        class _SingleConcatReranker(BaseReranker):
            name = "qwen_term_single"
            def __init__(self, inner: BaseReranker) -> None:
                self._inner = inner
            async def rerank(self, query: str, candidates: Sequence[Dict[str, Any]], top_k: int = 5) -> RerankResult:
                aug_q = MCPToolManager._build_terminology_augmented_query(query, term_by_query.get(query))
                return await self._inner.rerank(aug_q, candidates, top_k=top_k)
            async def aclose(self) -> None:
                return None

        for k_val in (5, 10, 20):
            await _run_rr(f"qwen_raw_{k_val}", "pool_curve_qwen", qwen_rr, raw_pools[k_val], uses_rewrite=False)
        await _run_rr("qwen_polluted_10_plus_10", "pollution_qwen", qwen_rr, polluted_pool, uses_rewrite=False)
        await _run_rr("qwen_rewrite_10", "equal_budget_qwen", qwen_rr, rewrite_10_pool, uses_rewrite=True)
        await _run_rr("qwen_rewrite_full", "rewrite_full_qwen", qwen_rr, rewrite_full_pool, uses_rewrite=True)
        await _run_rr("qwen_rewrite_online", "rewrite_online_qwen", _SingleConcatReranker(qwen_rr), rewrite_full_pool, uses_rewrite=True)

    # ── Compute paired exact McNemar comparisons ──
    pairs = [
        ("bge_raw_10", "bge_polluted_10_plus_10"),
        ("bge_raw_10", "bge_rewrite_10"),
        ("bge_raw_10", "bge_rewrite_full"),
        ("qwen_raw_10", "qwen_polluted_10_plus_10"),
        ("qwen_raw_10", "qwen_rewrite_10"),
        ("qwen_raw_10", "qwen_rewrite_full"),
        ("qwen_raw_10", "qwen_rewrite_online"),
    ]
    comparisons: Dict[str, Any] = {}
    for a_key, b_key in pairs:
        if a_key in per_case_hits and b_key in per_case_hits:
            a_h1 = [per_case_hits[a_key][cid]["hit1"] for cid in pos_ids]
            b_h1 = [per_case_hits[b_key][cid]["hit1"] for cid in pos_ids]
            a_h3 = [per_case_hits[a_key][cid]["hit3"] for cid in pos_ids]
            b_h3 = [per_case_hits[b_key][cid]["hit3"] for cid in pos_ids]
            comparisons[f"{a_key}__vs__{b_key}"] = {
                "hit_at_1": mcnemar_exact(a_h1, b_h1),
                "hit_at_3": mcnemar_exact(a_h3, b_h3),
            }

    return {
        "dataset": dataset_key,
        "suite_name": suite_name,
        "suite_description": suite_desc,
        "total_cases": len(cases),
        "positive_cases": len(pos_ids),
        "negative_cases": len(cases) - len(pos_ids),
        "distractor_seed": seed,
        "strategies": strategies_out,
        "comparisons": comparisons,
        "per_case_hits": per_case_hits,
        "pos_ids": pos_ids,
    }


def _pool_mechanism_datasets(ds_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Pool paired binary outcomes across longdoc_hard (22) + longdoc (45) = 67 positive queries."""
    from bench.stats import mcnemar_exact, wilson_ci

    keys = list(ds_results.keys())
    if len(keys) < 2:
        return {}
    shared_strats = [
        s for s in ds_results[keys[0]]["strategies"]
        if all(s in ds_results[k]["strategies"] for k in keys[1:])
    ]
    pooled_strats: Dict[str, Any] = {}
    pooled_hits: Dict[str, Tuple[List[bool], List[bool]]] = {}
    n_pos_total = sum(ds_results[k]["positive_cases"] for k in keys)
    n_neg_total = sum(ds_results[k]["negative_cases"] for k in keys)

    for s in shared_strats:
        all_h1: List[bool] = []
        all_h3: List[bool] = []
        ndcg_sum = 0.0
        rec_sum = 0.0
        for k in keys:
            pids = ds_results[k]["pos_ids"]
            pch = ds_results[k]["per_case_hits"][s]
            all_h1.extend(pch[cid]["hit1"] for cid in pids)
            all_h3.extend(pch[cid]["hit3"] for cid in pids)
            ndcg_sum += ds_results[k]["strategies"][s]["ndcg_at_k"] * len(pids)
            rec_sum += ds_results[k]["strategies"][s]["recall_all"] * len(pids)
        pooled_hits[s] = (all_h1, all_h3)
        h1_cnt = sum(1 for x in all_h1 if x)
        h3_cnt = sum(1 for x in all_h3 if x)
        pooled_strats[s] = {
            "group": ds_results[keys[0]]["strategies"][s]["group"],
            "positive_count": n_pos_total,
            "negative_count": n_neg_total,
            "hit_at_1": round(h1_cnt / n_pos_total, 4),
            "hit_at_1_ci95": list(wilson_ci(h1_cnt, n_pos_total)),
            "hit_at_3": round(h3_cnt / n_pos_total, 4),
            "hit_at_3_ci95": list(wilson_ci(h3_cnt, n_pos_total)),
            "recall_all": round(rec_sum / n_pos_total, 4),
            "ndcg_at_k": round(ndcg_sum / n_pos_total, 4),
        }

    pooled_comps: Dict[str, Any] = {}
    for pair_key in ds_results[keys[0]]["comparisons"]:
        a_key, b_key = pair_key.split("__vs__")
        if a_key in pooled_hits and b_key in pooled_hits:
            pooled_comps[pair_key] = {
                "hit_at_1": mcnemar_exact(pooled_hits[a_key][0], pooled_hits[b_key][0]),
                "hit_at_3": mcnemar_exact(pooled_hits[a_key][1], pooled_hits[b_key][1]),
            }

    return {
        "dataset": "longdoc_pooled",
        "total_cases": n_pos_total + n_neg_total,
        "positive_cases": n_pos_total,
        "negative_cases": n_neg_total,
        "source_datasets": keys,
        "strategies": pooled_strats,
        "comparisons": pooled_comps,
    }


def cmd_mechanism_bench(tag: Optional[str] = None, concurrency: int = 4, seed: int = 42) -> pathlib.Path:
    ok, errs = verify_frozen_manifest()
    if not ok:
        print("FREEZE CHECK FAILED — refusing to run mechanism benchmark:", file=sys.stderr)
        for e in errs:
            print("  -", e, file=sys.stderr)
        sys.exit(2)

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    from core.embeddings import EmbeddingProvider
    from evaluation.rerankers import DedicatedReranker, build_qwen_reranker_from_env

    ts = tag or f"mechanism-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_dir = RESULTS_DIR / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    async def _run_all() -> Tuple[Dict[str, Any], float]:
        t0 = time.monotonic()
        bge_provider = EmbeddingProvider(provider="auto", cache_size=0)
        kb = _PrebuiltChromaKB(
            ROOT / "data/chroma_ablation/longdoc_bge_m3_parent_child",
            provider=bge_provider,
            chunking_name="parent_child",
        )
        bge_rr = DedicatedReranker()
        qwen_rr = build_qwen_reranker_from_env()
        ds_results: Dict[str, Dict[str, Any]] = {}
        try:
            for ds_key, rel_suite in (
                ("longdoc_hard", "data/eval/suites/rag_longdoc_hard_v1.json"),
                ("longdoc", "data/eval/suites/rag_longdoc_v1.json"),
            ):
                ds_results[ds_key] = await _run_mechanism_dataset(
                    dataset_key=ds_key,
                    suite_path=ROOT / rel_suite,
                    kb=kb,
                    bge_rr=bge_rr,
                    qwen_rr=qwen_rr,
                    concurrency=concurrency,
                    seed=seed,
                )
        finally:
            await bge_rr.aclose()
            if qwen_rr is not None:
                await qwen_rr.aclose()
            bge_provider.close()
        return ds_results, round(time.monotonic() - t0, 2)

    ds_results, elapsed_s = asyncio.run(_run_all())
    pooled = _pool_mechanism_datasets(ds_results)

    # Save raw (including per_case_hits) and clean summary (without bulky per_case_hits)
    raw_payload = {
        "schema_version": "2.0",
        "run_id": ts,
        "kind": "mechanism_bench",
        "commit": git_head_short(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": elapsed_s,
        "distractor_seed": seed,
        **RETRIEVAL_ENGINE_HEADER,
        "datasets": ds_results,
        "pooled": pooled,
    }
    raw_path = out_dir / "mechanism_raw.json"
    raw_path.write_text(json.dumps(raw_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    clean_datasets: Dict[str, Any] = {}
    for k, v in ds_results.items():
        clean_datasets[k] = {fk: fv for fk, fv in v.items() if fk not in ("per_case_hits", "pos_ids")}
    if pooled:
        clean_datasets["longdoc_pooled"] = pooled

    summary = {
        "run_id": ts,
        "kind": "mechanism_bench",
        "commit": raw_payload["commit"],
        "generated_at": raw_payload["generated_at"],
        "elapsed_s": elapsed_s,
        "distractor_seed": seed,
        **RETRIEVAL_ENGINE_HEADER,
        "datasets": clean_datasets,
    }
    sum_path = out_dir / "summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "run_id": ts,
        "kind": "mechanism_bench",
        "commit": raw_payload["commit"],
        "generated_at": raw_payload["generated_at"],
        "frozen_manifest_sha256": sha256_file(MANIFEST_PATH),
        "command": "python -m bench.cli mechanism-bench",
        **RETRIEVAL_ENGINE_HEADER,
        "files": {
            "mechanism_raw.json": {"sha256": sha256_file(raw_path), "bytes": raw_path.stat().st_size},
            "summary.json": {"sha256": sha256_file(sum_path), "bytes": sum_path.stat().st_size},
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved mechanism benchmark to {out_dir.relative_to(ROOT)} in {elapsed_s}s")
    return out_dir


def _load_summary(path_str: str) -> Dict[str, Any]:
    p = pathlib.Path(path_str)
    if p.is_dir():
        p = p / "summary.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _fmt_pct(val: Optional[float]) -> str:
    return "-" if val is None else f"{val * 100:.1f}%"


def _fmt_ms(val: Optional[float]) -> str:
    return "-" if val is None else f"{val:.0f}ms"


def cmd_summary(run_path: str) -> None:
    s = _load_summary(run_path)
    print(f"# Run: {s.get('run_id')} (commit {s.get('commit')}, kind={s.get('kind')})\n")
    for ds_key, ds_val in (s.get("datasets") or {}).items():
        print(f"## Dataset: `{ds_key}` (total={ds_val.get('total_cases')}, pos={ds_val.get('positive_cases')}, neg={ds_val.get('negative_cases')})\n")
        print("| Strategy | Hit@1 | Hit@3 | Recall@All | NDCG@5 | EvRec@5 | NegRej | P50 | P95 | OutTok |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k, m in (ds_val.get("strategies") or {}).items():
            print(
                f"| `{k}` | {_fmt_pct(m.get('hit_at_1'))} | {_fmt_pct(m.get('hit_at_3'))} | "
                f"{_fmt_pct(m.get('recall_all'))} | {_fmt_pct(m.get('ndcg_at_k'))} | "
                f"{_fmt_pct(m.get('evidence_recall_at_k'))} | {_fmt_pct(m.get('negative_rejection_rate'))} | "
                f"{_fmt_ms(m.get('latency_p50_ms'))} | {_fmt_ms(m.get('latency_p95_ms'))} | "
                f"{m.get('total_output_tokens', 0)} |"
            )
        print()


def cmd_diff(path_a: str, path_b: str) -> None:
    sa, sb = _load_summary(path_a), _load_summary(path_b)
    print(f"# Diff: `{sa.get('run_id')}` -> `{sb.get('run_id')}`\n")
    shared_ds = [d for d in (sa.get("datasets") or {}) if d in (sb.get("datasets") or {})]
    if not shared_ds:
        print("No overlapping datasets between runs.")
        return
    for ds_key in shared_ds:
        st_a = sa["datasets"][ds_key]["strategies"]
        st_b = sb["datasets"][ds_key]["strategies"]
        print(f"## Dataset: `{ds_key}`\n")
        print("| Strategy | Hit@1 (A -> B / Δ) | NDCG@5 (A -> B / Δ) | NegRej (A -> B) | P95 (A -> B / Δ) |")
        print("|---|---|---|---|---|")
        for k in st_b:
            mb = st_b[k]
            ma = st_a.get(k)
            if ma is None:
                print(
                    f"| `{k}` (new) | - -> {_fmt_pct(mb.get('hit_at_1'))} | "
                    f"- -> {_fmt_pct(mb.get('ndcg_at_k'))} | - -> {_fmt_pct(mb.get('negative_rejection_rate'))} | "
                    f"- -> {_fmt_ms(mb.get('latency_p95_ms'))} |"
                )
                continue
            dh1 = (mb["hit_at_1"] - ma["hit_at_1"]) * 100
            dnd = (mb["ndcg_at_k"] - ma["ndcg_at_k"]) * 100
            dp95 = mb["latency_p95_ms"] - ma["latency_p95_ms"]
            print(
                f"| `{k}` | {_fmt_pct(ma['hit_at_1'])} -> {_fmt_pct(mb['hit_at_1'])} ({dh1:+.1f}pp) | "
                f"{_fmt_pct(ma['ndcg_at_k'])} -> {_fmt_pct(mb['ndcg_at_k'])} ({dnd:+.1f}pp) | "
                f"{_fmt_pct(ma['negative_rejection_rate'])} -> {_fmt_pct(mb['negative_rejection_rate'])} | "
                f"{_fmt_ms(ma['latency_p95_ms'])} -> {_fmt_ms(mb['latency_p95_ms'])} ({dp95:+.0f}ms) |"
            )
        print()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="bench.cli", description="Reproducible evidence & freeze CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("freeze-generate", help="Generate bench/frozen_manifest.json")
    sub.add_parser("freeze-check", help="Verify all frozen dataset/rubric SHA-256 hashes")

    p_rescue = sub.add_parser("rescue-baseline", help="Archive local data/eval baseline into bench/results/")
    p_rescue.add_argument("--tag", default=None)

    p_ablate = sub.add_parser("ablate-key", help="Re-run 3 key ablations on frozen longdoc_hard")
    p_ablate.add_argument("--tag", default=None)
    p_ablate.add_argument("--concurrency", type=int, default=3)

    p_mech = sub.add_parser("mechanism-bench", help="Run pool-size, pool-pollution, equal-budget & McNemar stats on 25+50 frozen cases")
    p_mech.add_argument("--tag", default=None)
    p_mech.add_argument("--concurrency", type=int, default=4)
    p_mech.add_argument("--seed", type=int, default=42)

    for name, help_text in (
        ("noise", "Repeat the raw and online rewrite strategies and probe fixed-input Qwen scores"),
        ("rewrite-decomp", "Repeat the four rewrite controls on the hard long-doc and short-card suites"),
    ):
        experiment = sub.add_parser(name, help=help_text)
        experiment.add_argument("--repeat", type=int, default=1)
        experiment.add_argument("--resume", metavar="RUN_ID", help="Continue an incomplete results directory")

    p_sum = sub.add_parser("summary", help="Print Markdown summary for a run directory")
    p_sum.add_argument("run_dir")

    p_diff = sub.add_parser("diff", help="Diff two bench/results/<run> directories")
    p_diff.add_argument("run_a")
    p_diff.add_argument("run_b")

    args = parser.parse_args(argv)
    if args.cmd == "freeze-generate":
        manifest = build_frozen_manifest()
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {MANIFEST_PATH.relative_to(ROOT)} ({len(manifest['tracked_files'])} tracked, {len(manifest['local_corpus'])} local corpus)")
        return 0
    if args.cmd == "freeze-check":
        ok, errs = verify_frozen_manifest()
        if ok:
            print("FREEZE CHECK PASS: all frozen suites, rubrics, fixtures, and corpus hashes match.")
            return 0
        for e in errs:
            print("FAIL:", e, file=sys.stderr)
        return 1
    if args.cmd == "rescue-baseline":
        cmd_rescue_baseline(tag=args.tag)
        return 0
    if args.cmd == "ablate-key":
        cmd_ablate_key(tag=args.tag, concurrency=args.concurrency)
        return 0
    if args.cmd == "mechanism-bench":
        cmd_mechanism_bench(tag=args.tag, concurrency=args.concurrency, seed=args.seed)
        return 0
    if args.cmd in {"noise", "rewrite-decomp"}:
        if args.repeat < 1:
            parser.error("--repeat must be >= 1")
        from bench.rewrite_experiments import run_experiment

        try:
            run_experiment(args.cmd, args.repeat, args.resume)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Experiment failed: {exc}", file=sys.stderr)
            return 1
        return 0
    if args.cmd == "summary":
        cmd_summary(args.run_dir)
        return 0
    if args.cmd == "diff":
        cmd_diff(args.run_a, args.run_b)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
