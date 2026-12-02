"""
Evaluation dataset & rubric freeze protocol test.

Any byte modification to frozen suites, rubrics, few-shot calibration examples,
memory eval fixtures, or the base knowledge JSON fails this test immediately.
"""
from __future__ import annotations

import json
import pathlib

from bench.cli import MANIFEST_PATH, ROOT, verify_frozen_manifest


def test_frozen_manifest_exists_and_is_complete() -> None:
    assert MANIFEST_PATH.exists(), "bench/frozen_manifest.json is missing"
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    tracked = data.get("tracked_files") or {}
    expected_suites = [
        "data/eval/suites/e2e_fitness_v1.json",
        "data/eval/suites/judge_negative_anchors_v3.json",
        "data/eval/suites/rag_longdoc_hard_v1.json",
        "data/eval/suites/rag_longdoc_v1.json",
        "data/eval/suites/rag_retrieval_lite_v1.json",
        "data/eval/suites/rag_retrieval_v1.json",
    ]
    for suite in expected_suites:
        assert suite in tracked, f"Suite missing from freeze manifest: {suite}"
        assert (ROOT / suite).exists(), f"Suite file missing on disk: {suite}"


def test_frozen_datasets_and_rubrics_unchanged() -> None:
    ok, errors = verify_frozen_manifest(MANIFEST_PATH)
    assert ok, "Frozen evaluation artifacts were modified:\n" + "\n".join(errors)


def test_rescued_baseline_artifacts_are_present_and_valid() -> None:
    baseline_dir = ROOT / "bench/results/baseline-6eb70c2"
    assert (baseline_dir / "manifest.json").exists(), "Rescued baseline manifest missing"
    assert (baseline_dir / "summary.json").exists(), "Rescued baseline summary missing"
    summary = json.loads((baseline_dir / "summary.json").read_text(encoding="utf-8"))
    assert "longdoc_hard" in (summary.get("datasets") or {})
    assert "short_lite" in (summary.get("datasets") or {})
