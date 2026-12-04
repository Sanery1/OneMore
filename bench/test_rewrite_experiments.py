import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.cli import ROOT
from bench.metrics import load_rag_suite, saved_case_ids
from bench.negative_extension import BASE_SUITE, EXTENSION, load_negative_extension
from bench.rewrite_experiments import _measure_round, controlled_pools
from bench.rewrite_report import _contrast, _distribution


def test_saved_cases_computation():
    def row(case_id, hit1, hit3, mrr, *, negative=False):
        return {
            "case_id": case_id, "is_negative": negative,
            "metrics": {"hit_at_1": hit1, "hit_at_3": hit3, "mrr": mrr},
        }

    before = [
        row("new_top1", 0, 1, 0.5), row("new_top3", 0, 0, 0.25),
        row("mrr_only", 0, 0, 0.0), row("same", 0, 1, 0.5),
        row("negative", 0, 0, 0.0, negative=True),
    ]
    after = [
        row("new_top1", 1, 1, 1.0), row("new_top3", 0, 1, 0.3333),
        row("mrr_only", 0, 0, 0.25), row("same", 0, 1, 0.5),
        row("negative", 1, 1, 1.0, negative=True), row("unpaired", 1, 1, 1.0),
    ]
    assert saved_case_ids(before, after) == ["new_top1", "new_top3", "mrr_only"]


def test_negative_extension_registration(tmp_path: Path):
    _, _, original = load_rag_suite(ROOT / BASE_SUITE)
    extension = load_negative_extension()
    assert sum(not case.is_negative for case in original) == 22
    assert sum(case.is_negative for case in original) == 3
    assert len(extension) >= 12 and all(case.is_negative for case in extension)
    assert not ({case.case_id for case in original} & {case.case_id for case in extension})

    for path in (BASE_SUITE, EXTENSION):
        dest = tmp_path / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / path).read_bytes())
    assert load_negative_extension(tmp_path) == extension
    dest = tmp_path / EXTENSION
    dest.write_bytes(dest.read_bytes().replace(b"LH_NEG04", b"LH_NEG01"))
    with pytest.raises(ValueError, match="Hash mismatch"):
        load_negative_extension(tmp_path)


def test_budget_uses_late_routes_and_preserves_the_rerank_control():
    def doc(n, score, chunk=0):
        return {
            "document_id": str(n), "parent_id": f"parent-{n}", "title": str(n),
            "chunk": chunk, "content": str(n), "score": score,
        }

    raw = [doc(n, 0.6 - n * 0.01) for n in range(10)]
    routes = {
        "original": raw,
        "terminology": [doc(1, 0.7, chunk=2), doc(10, 0.5)],
        "hyde": [doc(11, 0.9)],
        "step_back": [doc(12, 0.8)],
    }
    result = controlled_pools(routes)
    assert result["G1"] == result["G4"] == raw
    assert {doc["document_id"] for doc in result["G2"]} == {"0", "1", "2", "3", "4", "5", "6", "7", "8", "10"}
    assert [doc["document_id"] for doc in result["G3"][:3]] == ["11", "12", "1"]
    assert all(len(pool) == len({doc["parent_id"] for doc in pool}) == 10 for pool in result.values())


def test_resume_retries_only_unsaved_cases_and_restores_suite_order(tmp_path: Path):
    path = tmp_path / "round.jsonl"
    cases = [SimpleNamespace(case_id=label) for label in ("a", "b", "c")]
    attempted = []

    async def measure(case):
        attempted.append(case.case_id)
        if case.case_id == "b" and attempted.count("b") == 1:
            return None, RuntimeError("provider unavailable")
        return {"case_id": case.case_id}, None

    with pytest.raises(RuntimeError, match="1 cases pending retry"):
        asyncio.run(_measure_round(path, cases, measure))
    assert {json.loads(line)["case_id"] for line in path.read_text().splitlines()} == {"a", "c"}
    rows = asyncio.run(_measure_round(path, cases, measure))
    assert attempted[3:] == ["b"]
    assert [row["case_id"] for row in rows] == ["a", "b", "c"]


def test_paired_delta_compares_counts_before_rounding():
    keys = ("hit_at_1", "hit_at_3", "hit_at_5")
    left = _distribution([18, 18, 19, 18, 18], 22)
    right = _distribution([17, 17, 17, 17, 17], 22)
    groups = {"G2": dict.fromkeys(keys, left), "G1": dict.fromkeys(keys, right)}
    result = _contrast(groups, "G2", "G1", {})["hit_at_1"]
    assert result["counts"] == [1, 1, 2, 1, 1]
    assert result["noise_floor_cases"] == 1
    assert result["versus_noise_floor"] == "大于"
