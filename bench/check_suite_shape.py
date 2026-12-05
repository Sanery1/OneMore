"""题集形状检查：登记冻结前必须跑一遍。

用法（在仓库根目录）::

    python bench/check_suite_shape.py \
        --suite  data/eval/suites/citation_v2.json \
        --corpus data/eval/long_docs \
        --baseline data/eval/suites/citation_v1.json

退出码：有 ERROR 为 1，只有 WARN 为 0。WARN 必须人工逐条判，不算通过。

设计取舍：这里只把**可机械判定**的规则做成 ERROR；「一题一事实」需要语感，
工具只负责把候选拎出来摆到一起，由人两秒钟内做决定。工具不假装能判语义。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REFERENCE_FREE_TYPES = {"unsupported"}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_parents(corpus: Path) -> dict[str, str]:
    """用线上同一套分块器重建父块文本，返回 {parent_id: 正文}。"""
    sys.path.insert(0, str(Path.cwd()))
    from tooling.chunking import build_chunking_strategy

    parents: dict[str, list] = {}
    for doc in sorted(corpus.glob("*.md")):
        text = doc.read_text(encoding="utf-8").strip()
        if not text:
            continue
        items = build_chunking_strategy("parent_child").chunk(text, title=doc.stem, document_id="")
        for item in items:
            parents.setdefault(item.parent_id, []).append(item)
    return {
        pid: "".join(x.content for x in sorted(parts, key=lambda y: y.child_index))
        for pid, parts in parents.items()
    }


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text)


def question_clauses(query: str) -> list[str]:
    """按问号切出题面里的疑问分句，供人工判断是不是两个独立事实。"""
    parts = [p.strip() for p in re.split(r"[？?]", query) if p.strip()]
    return parts


def check(suite: dict, parents: dict[str, str] | None, baseline: dict | None) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    cases = suite.get("cases") or []
    if not cases:
        errors.append("题集为空")

    seen_ids: set[str] = set()
    seen_queries: set[str] = set()
    seen_claims: dict[str, str] = {}
    block_use: dict[str, list[str]] = {}

    baseline_queries = {c["query"] for c in (baseline or {}).get("cases", [])}

    for case in cases:
        cid = case.get("case_id", "<无编号>")
        ctype = case.get("type")
        query = str(case.get("query") or "").strip()
        doc_ids = case.get("expected_doc_ids") or []
        claim = str(case.get("expected_claim") or "").strip()

        if cid in seen_ids:
            errors.append(f"[ERROR] {cid}: case_id 重复")
        seen_ids.add(cid)

        if not query:
            errors.append(f"[ERROR] {cid}: query 为空")
        if query in seen_queries:
            errors.append(f"[ERROR] {cid}: query 与本卷其它题重复")
        seen_queries.add(query)
        if query in baseline_queries:
            errors.append(f"[ERROR] {cid}: query 与 baseline 题集重复")

        if ctype in REFERENCE_FREE_TYPES:
            if doc_ids:
                errors.append(f"[ERROR] {cid}: 拒答题不得登记 expected_doc_ids")
            if claim:
                warnings.append(f"[WARN]  {cid}: 拒答题填写了 expected_claim，确认是否有意")
            continue

        if not doc_ids:
            errors.append(f"[ERROR] {cid}: 非拒答题必须登记 expected_doc_ids")
        if not claim:
            errors.append(f"[ERROR] {cid}: 非拒答题必须登记 expected_claim")

        if claim:
            if claim in seen_claims:
                warnings.append(
                    f"[WARN]  {cid}: expected_claim 与 {seen_claims[claim]} 完全相同，确认是否为同一事实"
                )
            else:
                seen_claims[claim] = cid

        if parents is not None:
            for pid in doc_ids:
                if pid not in parents:
                    errors.append(f"[ERROR] {cid}: expected_doc_ids 中的 {pid} 不在语料重建的 ID 空间里")
            first = doc_ids[0] if doc_ids else None
            if first in parents and claim and normalize(claim) not in normalize(parents[first]):
                errors.append(f"[ERROR] {cid}: expected_claim 不是 {first} 的逐字子串")

        for pid in doc_ids:
            block_use.setdefault(pid, []).append(cid)

        clauses = question_clauses(query)
        if len(clauses) > 1 and len(doc_ids) == 1:
            warnings.append(
                f"[WARN]  {cid}: 题面 {len(clauses)} 个疑问分句，只登记 {len(doc_ids)} 个父块 —— 确认不是两个独立事实"
            )
            for index, clause in enumerate(clauses, 1):
                warnings.append(f"          ({index}) {clause}")
        elif len(doc_ids) > 1:
            warnings.append(f"[INFO]  {cid}: 登记了 {len(doc_ids)} 个父块，确认每个都真的回答了题面的一部分")

    for pid, users in sorted(block_use.items(), key=lambda kv: -len(kv[1])):
        if len(users) > 1:
            warnings.append(f"[INFO]  {pid} 被 {len(users)} 道题共用：{', '.join(users)}")

    return errors, warnings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, help="语料目录；给出则校验 ID 空间与逐字子串")
    parser.add_argument("--baseline", type=Path, help="旧卷路径；给出则检查跨卷重复")
    parser.add_argument("--quiet-warn", action="store_true", help="只打印 ERROR")
    args = parser.parse_args()

    parents = build_parents(args.corpus) if args.corpus else None
    if parents is not None and not parents:
        parser.exit(2, f"语料目录 {args.corpus} 没有可用父块\n")

    suite = load(args.suite)
    baseline = load(args.baseline) if args.baseline else None
    errors, warnings = check(suite, parents, baseline)

    if parents is not None:
        print(f"ID 空间：{len(parents)} 个父块（由 {args.corpus} 重建）")
    for line in errors:
        print(line)
    if not args.quiet_warn:
        for line in warnings:
            print(line)

    total = len(suite.get("cases") or [])
    print(f"\n共 {total} 题：ERROR {len(errors)}，WARN {sum(1 for w in warnings if w.startswith('[WARN]'))}")
    if errors:
        parser.exit(1)
    print("机械检查通过。WARN 仍需人工逐条确认，确认后方可登记冻结。")


if __name__ == "__main__":
    main()