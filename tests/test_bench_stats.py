"""Unit tests for statistical helpers (Wilson CI, exact McNemar) and distractor injection."""
from __future__ import annotations

from bench.stats import inject_distractors, mcnemar_exact, wilson_ci


def test_wilson_ci_known_values() -> None:
    lo, hi = wilson_ci(15, 22)
    assert 0.46 < lo < 0.49
    assert 0.83 < hi < 0.85

    lo2, hi2 = wilson_ci(21, 22)
    assert 0.77 < lo2 < 0.80
    assert 0.98 < hi2 <= 1.0

    assert wilson_ci(0, 0) == (0.0, 0.0)


def test_mcnemar_exact_discordant_pairs() -> None:
    # 3:0 discordant pairs -> exact two-sided p = 2 * (1/8) = 0.25
    a = [True] * 21 + [False]
    b = [True] * 18 + [False] * 4
    res = mcnemar_exact(a, b)
    assert res["a_wins"] == 3
    assert res["b_wins"] == 0
    assert res["discordant"] == 3
    assert res["p_value"] == 0.25
    assert res["significant_005"] is False

    # 8:0 discordant pairs -> p = 2 / 256 = 0.0078 < 0.05
    a2 = [True] * 10
    b2 = [True] * 2 + [False] * 8
    res2 = mcnemar_exact(a2, b2)
    assert res2["p_value"] == 0.0078
    assert res2["significant_005"] is True

    # 0:0 discordant pairs -> p = 1.0
    res3 = mcnemar_exact([True, False], [True, False])
    assert res3["p_value"] == 1.0


def test_inject_distractors_is_deterministic_and_excludes_gold_and_duplicates() -> None:
    base = [{"parent_id": "p0", "content": "gold doc", "is_gold": True}]
    pool = [
        {"parent_id": "p0", "content": "gold doc", "is_gold": True},
        {"parent_id": "p1", "content": "another gold", "is_gold": True},
        *[{"parent_id": f"d{i}", "content": f"distractor {i}", "is_gold": False} for i in range(20)],
    ]
    out1 = inject_distractors(base, pool, k=10, seed=42, case_id="c1", is_gold_fn=lambda d: bool(d.get("is_gold")))
    out2 = inject_distractors(base, pool, k=10, seed=42, case_id="c1", is_gold_fn=lambda d: bool(d.get("is_gold")))
    assert out1 == out2
    assert len(out1) == 11
    assert all(not d.get("is_gold") for d in out1[1:])
    assert len({d["parent_id"] for d in out1}) == 11
