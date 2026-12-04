"""Repeated online measurements for the noise and rewrite controls."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path
from typing import Any

from bench.cli import (
    MANIFEST_PATH, RESULTS_DIR, ROOT, _PrebuiltChromaKB, git_head_short, sha256_file,
    verify_frozen_manifest,
)
from bench.metrics import RAGCase, _dedupe_docs, compute_ranking_metrics, dedupe_parent_candidates, load_rag_suite
from bench.negative_extension import BASE_SUITE, EXTENSION, EXTENSION_SHA256, load_negative_extension

LONG = "rag_longdoc_hard_v1"
SHORT = "rag_retrieval_v1"
ROUTES = ("original", "terminology", "hyde", "step_back")
HITS = ("hit_at_1", "hit_at_3", "hit_at_5")
NOISE_GROUPS = ("qwen_raw_10", "qwen_rewrite_online")
CONTRASTS = (("G2", "G1"), ("G3", "G2"), ("G4", "G1"))
REWRITE_TIMEOUT_S = 45


def controlled_pools(routes: dict[str, list[dict]]) -> dict[str, list[dict]]:
    raw = routes["original"]
    term_pool = dedupe_parent_candidates(chain(raw[:5], routes["terminology"][:5], raw))[:10]
    all_candidates = sorted(
        [doc for route in ROUTES for doc in routes[route][:5]], key=lambda doc: -doc["score"]
    )
    all_pool = dedupe_parent_candidates(chain(all_candidates, raw))[:10]
    return {
        "G1": raw,
        "G2": sorted(term_pool, key=lambda doc: -doc["score"]),
        "G3": sorted(all_pool, key=lambda doc: -doc["score"]),
        "G4": raw,
    }


def _doc_ref(doc: dict) -> dict:
    return {
        "id": doc.get("parent_id") or f"{doc['document_id']}:{doc['chunk']}",
        "title": doc["title"],
        "topic": doc.get("topic"),
        "similarity": doc["score"],
        "text_sha256": hashlib.sha256(doc["content"].encode()).hexdigest(),
    }


async def _embed(provider: Any, queries: list[str]) -> dict[str, list[float]]:
    import httpx

    for attempt in range(5):
        await asyncio.sleep(max(0, provider.retry_at - time.monotonic()))
        try:
            embeddings = await asyncio.to_thread(provider.embed_texts, queries)
            break
        except RuntimeError as exc:
            transient = isinstance(exc.__cause__, httpx.TransportError) or provider.last_error in {
                "http_408", "http_429", "http_500", "http_502", "http_503", "http_504"
            }
            # A parallel call may have opened the provider's cooldown.
            concurrent_cooldown = exc.__cause__ is None and provider.in_cooldown
            if attempt == 4 or not (transient or concurrent_cooldown):
                raise
    if any(len(vector) != 1024 for vector in embeddings):
        raise ValueError("Expected 1024-dimensional BGE-M3 query vectors")
    return dict(zip(queries, embeddings, strict=True))


def _recall(
    kb: _PrebuiltChromaKB, case: RAGCase, queries: dict[str, str],
    vectors: dict[str, list[float]], noise: bool,
) -> dict[str, list[dict]]:
    hits = {}
    for route, query in queries.items():
        limit = 10 if route == "original" else 5
        vector = vectors[query]
        docs = kb.search_with_vec(vector, limit, case.topic, exhaustive_parents=not noise)
        if not noise and len(docs) < limit:
            unfiltered = kb.search_with_vec(vector, limit, exhaustive_parents=True)
            docs = dedupe_parent_candidates(chain(docs, unfiltered))[:limit]
        hits[route] = docs
    if noise:
        hits["online_original"] = kb.search_with_vec(vectors[case.query], 5, case.topic)
    return hits


async def _rewrite(case: RAGCase) -> dict[str, str]:
    from tooling.query_rewrite import execute_query_rewrite

    for attempt in range(3):
        result = await execute_query_rewrite(case.query, strategy="heterogeneous", timeout_s=REWRITE_TIMEOUT_S)
        if not result.fallback_to_original:
            return result.perspectives
        if attempt < 2:
            await asyncio.sleep(attempt + 1)
    failure = (result.error or "unknown failure").partition(":")[0]
    raise RuntimeError(f"{case.case_id}: rewrite failed after three attempts ({failure})")


async def _rank(rr: Any, case: RAGCase, query: str, docs: list[dict], top_k: int) -> Any:
    for attempt in range(3):
        result = await rr.rerank(query, docs, top_k=top_k)
        if result.reranked or attempt == 2:
            break
        await asyncio.sleep(attempt + 1)
    scores = (result.extra or {}).get("scores_by_idx", {})
    if (
        not result.reranked or len(result.order) != top_k
        or any(not math.isfinite(value) for value in scores.values())
    ):
        raise RuntimeError(f"{case.case_id}: {rr.model} failed to rank {len(docs)} candidates")
    return result


async def _measure_case(kb: _PrebuiltChromaKB, rr: Any, case: RAGCase, noise: bool) -> dict:
    from tooling.tool_manager import MCPToolManager

    perspectives = await _rewrite(case)
    queries = {"original": case.query}
    queries.update({key: perspectives[key] for key in ROUTES[1:] if perspectives.get(key)})
    vectors = await _embed(kb.provider, list(dict.fromkeys(queries.values())))
    routed = await asyncio.to_thread(_recall, kb, case, queries, vectors, noise)
    routes = {key: routed.get(key, []) for key in ROUTES}
    raw = routes["original"]
    augmented = MCPToolManager._build_terminology_augmented_query(case.query, queries.get("terminology"))
    if noise:
        if len(raw) < 5:
            raise RuntimeError(f"{case.case_id}: raw recall returned fewer than five candidates")
        # The online strategy performs a separate per-route Top-5 recall and dedupes in query order.
        online_pool = _dedupe_docs([routed["online_original"], *(routes[key] for key in ROUTES[1:])])
        pools = dict(zip(NOISE_GROUPS, [raw, online_pool], strict=True))
        rank_queries = dict(zip(NOISE_GROUPS, [case.query, augmented], strict=True))
    else:
        pools = controlled_pools(routes)
        if any(len(pool) != 10 for pool in pools.values()):
            raise ValueError(f"{case.case_id}: could not construct four Top-10 pools")
        rank_queries = {key: case.query for key in pools}
        rank_queries["G4"] = augmented

    groups = {}
    for key, pool in pools.items():
        result = await _rank(rr, case, rank_queries[key], pool, 5)
        groups[key] = {
            "rank_query": rank_queries[key],
            "pool": [_doc_ref(doc) for doc in pool],
            "metrics": compute_ranking_metrics(result.docs, case, top_k=5),
            "order": result.order,
            "scores_by_index": result.extra["scores_by_idx"],
            "rerank_ms": result.latency_ms,
        }
    return {
        "case_id": case.case_id, "query": case.query, "topic": case.topic,
        "query_type": case.query_type, "is_negative": case.is_negative,
        "rewrite_queries": queries, "routes": {key: [_doc_ref(doc) for doc in docs[:5]] for key, docs in routes.items()},
        "groups": groups,
    }


async def _probe(kb: _PrebuiltChromaKB, case: RAGCase) -> dict:
    import httpx
    from tooling.rerankers import build_qwen_reranker_from_env

    vectors = await _embed(kb.provider, [case.query])
    docs = await asyncio.to_thread(kb.search_with_vec, vectors[case.query], 10, case.topic)
    if not docs:
        raise ValueError("Fixed-input probe has no candidates")
    responses = []

    async def capture(response: httpx.Response) -> None:
        if response.is_success:
            await response.aread()
            rows = response.json().get("results") or []
            responses.append({
                "request_sha256": hashlib.sha256(response.request.content).hexdigest(),
                "api_order": [row["index"] for row in rows],
                "raw_scores_by_index": {
                    str(row["index"]): row.get("relevance_score", row.get("score")) for row in rows
                },
            })

    async with httpx.AsyncClient(event_hooks={"response": [capture]}) as client:
        rr = build_qwen_reranker_from_env(http_client=client)
        for _ in range(10):
            result = await _rank(rr, case, case.query, docs, len(docs))
            responses[-1]["rank_order"] = result.order
    if len(responses) != 10 or len({row["request_sha256"] for row in responses}) != 1:
        raise ValueError("Fixed-input probe did not get ten responses to byte-identical requests")
    if any(len(row["raw_scores_by_index"]) != len(docs) for row in responses):
        raise ValueError("Fixed-input probe is missing raw scores")
    ranges = {}
    for index in responses[0]["raw_scores_by_index"]:
        scores = [row["raw_scores_by_index"][index] for row in responses]
        ranges[index] = {"min": min(scores), "max": max(scores), "spread": max(scores) - min(scores)}
    return {
        "model": rr.model, "case_id": case.case_id, "query": case.query, "pool": [_doc_ref(doc) for doc in docs],
        "responses": responses, "score_ranges": ranges,
        "same_scores": all(value["spread"] == 0 for value in ranges.values()),
        "same_order": all(row["rank_order"] == responses[0]["rank_order"] for row in responses),
        "same_api_order": all(row["api_order"] == responses[0]["api_order"] for row in responses),
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


async def _measure_round(path: Path, cases: list[RAGCase], measure: Any) -> list[dict]:
    completed = {}
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                completed[row["case_id"]] = row
    pending = [case for case in cases if case.case_id not in completed]
    print(f"  {len(cases) - len(pending)} saved, {len(pending)} pending", flush=True)
    errors = []
    if pending:
        async with asyncio.TaskGroup() as tasks:
            jobs = [tasks.create_task(measure(case)) for case in pending]
            with path.open("a", encoding="utf-8", newline="\n") as stream:
                for job in asyncio.as_completed(jobs):
                    row, error = await job
                    if error is not None:
                        errors.append(error)
                        continue
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    stream.flush()
                    completed[row["case_id"]] = row
                    if len(completed) % 10 == 0 or len(completed) == len(cases):
                        print(f"  {len(completed)}/{len(cases)} cases saved", flush=True)
    if errors:
        raise RuntimeError(f"{path.name}: {len(errors)} cases pending retry; first error: {errors[0]}")
    return [completed[case.case_id] for case in cases]


async def _run(command: str, repeat: int, out: Path) -> None:
    from core.embeddings import EmbeddingProvider
    from tooling.rerankers import build_qwen_reranker_from_env

    noise = command == "noise"
    rr = build_qwen_reranker_from_env()
    if rr is None:
        raise RuntimeError("QWEN_RERANK_API_KEY is required")
    if not (os.getenv("RAG_REWRITE_API_KEY", "").strip() or os.getenv("ANTHROPIC_API_KEY", "").strip()):
        raise RuntimeError("RAG_REWRITE_API_KEY or ANTHROPIC_API_KEY is required")
    provider = EmbeddingProvider(provider="auto", cache_size=0, cooldown_s=3)
    try:
        if not provider.is_remote or provider.model.lower() != "baai/bge-m3":
            raise RuntimeError("A remote BAAI/bge-m3 embedding provider is required")
        configs = {LONG: (BASE_SUITE, "longdoc")}
        if not noise:
            configs[SHORT] = (f"data/eval/suites/{SHORT}.json", "short")
        metadata = {
            "kind": command, "command": f"python -m bench.cli {command} --repeat {repeat}",
            "run_id": out.name, "commit": git_head_short(), "repeat": repeat,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "embedding_model": provider.model, "reranker_model": rr.model, "reranker_instruction": rr.instruction,
            "reranker_max_doc_chars": rr.max_doc_chars,
            "rewrite_model": os.getenv("RAG_REWRITE_MODEL", "").strip() or os.getenv("ANTHROPIC_MODEL", ""),
            "frozen_manifest_sha256": sha256_file(MANIFEST_PATH, normalize_eol=True),
            "suites": {key: value[0] for key, value in configs.items()},
        }
        if not noise:
            metadata["negative_extension"] = {"path": EXTENSION, "sha256": EXTENSION_SHA256}
            metadata["pool_identity"] = "parent_id"
        previous_run = out / "run.json"
        if previous_run.exists():
            previous = json.loads(previous_run.read_text(encoding="utf-8"))
            for key in metadata.keys() - {"commit", "started_at"}:
                if previous.get(key) != metadata[key]:
                    raise ValueError(f"Cannot resume {out.name}: {key} differs")
            metadata = previous
        metadata["rewrite_request_timeout_seconds_for_new_cases"] = REWRITE_TIMEOUT_S
        _write_json(out / "run.json", metadata)

        semaphore = asyncio.Semaphore(4)
        all_rows = {}
        for dataset, (suite, prefix) in configs.items():
            _, _, cases = load_rag_suite(ROOT / suite)
            kb = _PrebuiltChromaKB(
                ROOT / f"data/chroma_ablation/{prefix}_bge_m3_parent_child",
                provider=provider, chunking_name="parent_child",
            )
            extra_ids = []
            if dataset == LONG:
                if noise:
                    if not (out / "fixed_input_probe.json").exists():
                        probe = await _probe(kb, next(case for case in cases if not case.is_negative))
                        _write_json(out / "fixed_input_probe.json", probe)
                else:
                    extra = load_negative_extension()
                    cases.extend(extra)
                    extra_ids = [case.case_id for case in extra]
            all_rows[dataset] = {"extra_ids": extra_ids, "runs": []}

            async def one(case: RAGCase) -> tuple[dict | None, Exception | None]:
                async with semaphore:
                    try:
                        return await _measure_case(kb, rr, case, noise), None
                    except (OSError, RuntimeError) as exc:
                        return None, exc

            for run in range(1, repeat + 1):
                print(f"{command} {dataset}: {run}/{repeat} ({len(cases)} cases)", flush=True)
                rows = await _measure_round(out / f"{dataset}-r{run:02d}.jsonl", cases, one)
                all_rows[dataset]["runs"].append(rows)

        from bench.rewrite_report import write_report

        write_report(out, metadata, all_rows)
    finally:
        await rr.aclose()
        provider.close()


def run_experiment(command: str, repeat: int, resume: str | None = None) -> None:
    from dotenv import load_dotenv

    ok, errors = verify_frozen_manifest()
    if not ok:
        raise ValueError("\n".join(errors))
    load_dotenv(ROOT / ".env")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")
    run_id = "noise-phase1" if command == "noise" and not (RESULTS_DIR / "noise-phase1").exists() else f"{command}-{stamp}"
    if resume:
        if Path(resume).name != resume or not resume.startswith(f"{command}-"):
            raise ValueError(f"Invalid run ID for {command}: {resume}")
        run_id = resume
    out = RESULTS_DIR / run_id
    if resume:
        if not (out / "run.json").is_file():
            raise ValueError(f"No run metadata found for {resume}")
    else:
        out.mkdir(parents=True)
    try:
        asyncio.run(_run(command, repeat, out))
    except ExceptionGroup as exc:
        raise RuntimeError(f"{out.name}: {exc.exceptions[0]}") from exc
    print(f"Saved {out.relative_to(ROOT)}", flush=True)
