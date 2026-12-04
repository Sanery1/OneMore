"""Additive registry for the hard long-doc negative examples."""

from __future__ import annotations

import json
from pathlib import Path

from bench.metrics import RAGCase

BASE_SUITE = "data/eval/suites/rag_longdoc_hard_v1.json"
EXTENSION = "bench/rag_longdoc_hard_v1_neg_ext.json"
EXTENSION_SHA256 = "e0f6ee4e512064a7b74b332d2499c95c056d4946c1584d002f0be236ed120c22"


def load_negative_extension(root: Path | None = None) -> list[RAGCase]:
    from bench.cli import ROOT, sha256_file

    root = root or ROOT
    path = root / EXTENSION
    if sha256_file(path, normalize_eol=True) != EXTENSION_SHA256:
        raise ValueError(f"Hash mismatch for {EXTENSION}")
    base = json.loads((root / BASE_SUITE).read_text(encoding="utf-8"))["cases"]
    extension = json.loads(path.read_text(encoding="utf-8"))
    extra = extension["cases"]
    if extension["extends"] != BASE_SUITE or len(extra) < 12:
        raise ValueError("Expected at least 12 additional hard long-doc negatives")
    if any(
        row["is_negative"] is not True
        or row["query_type"] != "negative"
        or row["topic"] not in {"training", "nutrition"}
        or any(row.get(field) for field in ("expected_doc_ids", "expected_titles", "expected_evidence"))
        for row in extra
    ):
        raise ValueError("The extension must consist of labeled negatives without gold targets")
    for field in ("case_id", "query"):
        values = [row[field].strip() for row in base + extra]
        if "" in values or len(set(values)) != len(values):
            raise ValueError(f"Hard long-doc suite contains empty or duplicate {field}")
    return [RAGCase.from_dict(row) for row in extra]
