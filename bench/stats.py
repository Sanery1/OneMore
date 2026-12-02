"""Pure-stdlib exact statistics and deterministic distractor injection for RAG benchmarks."""
from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Callable, Dict, List, Sequence, Tuple


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Return 95% Wilson score confidence interval (lo, hi) in [0.0, 1.0]."""
    if total <= 0:
        return (0.0, 0.0)
    p = max(0.0, min(1.0, successes / total))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def mcnemar_exact(a_hits: Sequence[bool], b_hits: Sequence[bool]) -> Dict[str, Any]:
    """
    Exact two-sided McNemar test on paired binary outcomes.

    a_wins: count(A=True, B=False)
    b_wins: count(A=False, B=True)
    p_value: exact two-sided binomial probability under p=0.5 over discordant pairs.
    """
    if len(a_hits) != len(b_hits):
        raise ValueError(f"Paired lengths differ: {len(a_hits)} vs {len(b_hits)}")
    a_wins = sum(1 for a, b in zip(a_hits, b_hits) if a and not b)
    b_wins = sum(1 for a, b in zip(a_hits, b_hits) if not a and b)
    n_disc = a_wins + b_wins
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(a_wins, b_wins)
        tail = sum(math.comb(n_disc, i) for i in range(0, k + 1)) / (2 ** n_disc)
        p_val = min(1.0, 2.0 * tail)
    return {
        "n_pairs": len(a_hits),
        "a_rate": round(sum(1 for x in a_hits if x) / len(a_hits), 4) if a_hits else 0.0,
        "b_rate": round(sum(1 for x in b_hits if x) / len(b_hits), 4) if b_hits else 0.0,
        "a_wins": a_wins,
        "b_wins": b_wins,
        "discordant": n_disc,
        "p_value": round(p_val, 4),
        "significant_005": p_val < 0.05,
    }


def _doc_identity(doc: Dict[str, Any]) -> str:
    pid = str(doc.get("parent_id") or "").strip()
    if pid:
        return f"pid:{pid}"
    content = str(doc.get("content") or "")
    return "sha:" + hashlib.sha256(content.encode("utf-8", errors="ignore")).hexdigest()[:16]


def inject_distractors(
    base_docs: Sequence[Dict[str, Any]],
    candidate_pool: Sequence[Dict[str, Any]],
    *,
    k: int = 10,
    seed: int = 42,
    case_id: str = "",
    is_gold_fn: Callable[[Dict[str, Any]], bool],
) -> List[Dict[str, Any]]:
    """
    Deterministically append `k` guaranteed non-gold distractors from `candidate_pool`
    that are not already present in `base_docs`.
    """
    existing = {_doc_identity(d) for d in base_docs}
    eligible: List[Dict[str, Any]] = []
    seen_eligible = set()
    for doc in candidate_pool:
        ident = _doc_identity(doc)
        if ident in existing or ident in seen_eligible:
            continue
        if is_gold_fn(doc):
            continue
        seen_eligible.add(ident)
        eligible.append(doc)

    rng = random.Random(f"{seed}:{case_id}")
    if len(eligible) <= k:
        picked = list(eligible)
    else:
        picked = rng.sample(eligible, k)
    return list(base_docs) + picked
