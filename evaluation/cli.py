"""
EchoMind 统一评测命令行入口（Step 2）

常用命令：
  1. 短卡片 91 题三阶段 + 三方重排横评（LLM vs 专用 Rerank vs Jev）：
     python -m evaluation.cli rag --suite data/eval/suites/rag_retrieval_v1.json --rerankers llm,rerank,jev

  2. 快速冒烟试跑（仅跑前 10 题验证 API 连通性与可视化输出）：
     python -m evaluation.cli rag --limit 10 --rerankers llm,rerank,jev

  3. 仅离线从 Step 1 traces.jsonl 回放评测：
     python -m evaluation.cli rag --offline-from-traces data/traces/traces.jsonl

  4. 导入 2 篇 20 万字训练长文档到独立隔离 Collection，并自动生成长文档测试集草稿：
     python -m evaluation.cli longdoc-ingest --input-dir data/eval/long_docs --suite-out data/eval/suites/rag_longdoc_v1.json

  5. 在独立长文档集合上跑三阶段 + 三方重排横评基线：
     python -m evaluation.cli rag --suite data/eval/suites/rag_longdoc_v1.json --kb-mode longdoc --rerankers llm,rerank,jev
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import sys
from typing import Any, List, Optional

from dotenv import load_dotenv

from evaluation.longdoc import (
    LongDocKnowledgeBase,
    generate_longdoc_suite_draft,
    load_long_documents_from_dir,
)
from evaluation.rag_dashboard import export_rag_dashboard_html
from evaluation.rag_evaluator import (
    RAGEvaluator,
    augment_rag_report_with_rerankers,
    default_llm_rewrite_query,
    load_rag_suite,
    save_rag_report,
)
from evaluation.rerankers import build_rerankers_from_names
from monitor.tracing import TraceStore


def _build_anthropic_client() -> Any:
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        return None
    import anthropic

    kwargs = {"api_key": api_key}
    base_url = os.getenv("ANTHROPIC_BASE_URL", "").strip()
    if base_url:
        kwargs["base_url"] = base_url
    return anthropic.AsyncAnthropic(**kwargs)


def _print_report_summary(report: dict) -> None:
    s1 = report["stages"]["stage1_raw"]
    s2 = report["stages"]["stage2_rewrite"]
    gain = report["stages"]["rewrite_gain"]
    cmp = report["stages"]["stage3_comparison"]
    top_k = report["top_k"]

    print("\n" + "=" * 78)
    print(f"RAG 三阶段评测完成 | 题集: {report['suite_name']} | 题数: {report['total_cases']} "
          f"(正 {report['positive_cases']} / 负 {report['negative_cases']}) | 耗时: {report['elapsed_s']}s")
    print("=" * 78)
    print(f"{'阶段 / 重排器':<24} {'Hit@1':>7} {'Hit@3':>7} {'Hit@5':>7} {'MRR':>7} {'NDCG@'+str(top_k):>8} {'P95(ms)':>9} {'成本($)':>10}")
    print("-" * 78)
    print(f"{'Stage 1 裸向量':<24} {s1['hit_at_1']*100:>6.1f}% {s1['hit_at_3']*100:>6.1f}% {s1['hit_at_5']*100:>6.1f}% "
          f"{s1['mrr']*100:>6.1f}% {s1['ndcg_at_k']*100:>7.1f}% {s1['latency_p95_ms']:>9.1f} {'0.00000':>10}")
    print(f"{'Stage 2 改写+并行召回':<24} {s2['hit_at_1']*100:>6.1f}% {s2['hit_at_3']*100:>6.1f}% {s2['hit_at_5']*100:>6.1f}% "
          f"{s2['mrr']*100:>6.1f}% {s2['ndcg_at_k']*100:>7.1f}% {s2['latency_p95_ms']:>9.1f} {'—':>10}")
    print(f"  ↳ 改写候选池召回净增益 (Recall@All): {s1['recall_all']*100:.1f}% → {s2['recall_all']*100:.1f}% "
          f"({gain['recall_all']*100:+.1f}%)")
    for name in report.get("reranker_order") or []:
        m = (cmp.get("rerankers") or {}).get(name)
        if not m:
            continue
        tag = f"Stage 3 · {name}"
        if cmp.get("recommended") == name:
            tag += " ★"
        print(f"{tag:<24} {m['hit_at_1']*100:>6.1f}% {m['hit_at_3']*100:>6.1f}% {m['hit_at_5']*100:>6.1f}% "
              f"{m['mrr']*100:>6.1f}% {m['ndcg_at_k']*100:>7.1f}% {m['latency_p95_ms']:>9.1f} {m['total_cost_usd']:>10.5f}")
    print("-" * 78)
    if cmp.get("recommended"):
        print(f"推荐采纳: {cmp['recommended']} — {cmp['recommendation_reason']}")
    print("=" * 78 + "\n")


async def _run_rag_eval(args: argparse.Namespace) -> int:
    suite_name, suite_desc, cases = load_rag_suite(args.suite)
    if args.limit and args.limit > 0:
        cases = cases[: args.limit]
    if not cases:
        print("错误：测试集为空。", file=sys.stderr)
        return 1

    # 在已有报告的同一候选池上增量补跑新的重排器（如补跑本地 Laya，100% 公平零重复开销）
    if args.augment_report:
        base_report = json.loads(pathlib.Path(args.augment_report).read_text(encoding="utf-8"))
        traces_src = args.traces_in or args.traces_out
        traces = TraceStore.load_from_jsonl(traces_src, limit=5000)
        reranker_names = [x.strip() for x in (args.rerankers or "").split(",") if x.strip()]
        rerankers = build_rerankers_from_names(
            reranker_names,
            llm_client=_build_anthropic_client() if "llm" in reranker_names else None,
            llm_model=os.getenv("ANTHROPIC_MODEL") or "claude-sonnet-4-20250514",
            llm_preview_char_limit=args.llm_preview_chars,
            jev_mode=args.jev_mode,
        )
        try:
            report = await augment_rag_report_with_rerankers(
                base_report,
                cases=cases,
                traces=traces,
                rerankers=rerankers,
                progress_cb=lambda done, total, cid: print(f"[{done:>3}/{total}] 补跑重排 {cid}", flush=True),
            )
        finally:
            for rr in rerankers:
                await rr.aclose()
        out_json = save_rag_report(report, args.output)
        out_html = export_rag_dashboard_html(report, args.html)
        _print_report_summary(report)
        print(f"报告 JSON: {out_json.resolve()}")
        print(f"白皮书 HTML: {out_html.resolve()}")
        return 0

    # 离线 Trace 回放模式
    if args.offline_from_traces:
        traces = TraceStore.load_from_jsonl(args.offline_from_traces, limit=2000)
        report = RAGEvaluator.evaluate_from_traces(
            traces,
            cases,
            suite_name=f"{suite_name}_offline",
            top_k=args.top_k,
        )
        out_json = save_rag_report(report, args.output)
        out_html = export_rag_dashboard_html(report, args.html)
        _print_report_summary(report)
        print(f"报告 JSON: {out_json.resolve()}")
        print(f"白皮书 HTML: {out_html.resolve()}")
        return 0

    # 选择知识库（短卡片默认库 vs 隔离长文档库）
    if args.kb_mode == "longdoc":
        kb = LongDocKnowledgeBase(
            chroma_path=args.longdoc_chroma_path,
            collection_name=args.longdoc_collection,
        )
        if kb.doc_count == 0:
            print(
                f"错误：独立长文档集合 {args.longdoc_collection} 为空。"
                f"请先运行 `python -m evaluation.cli longdoc-ingest --input-dir data/eval/long_docs`。",
                file=sys.stderr,
            )
            return 1
        search_fn = kb.search_async
    else:
        from tooling.knowledge_base import KnowledgeBase

        kb = KnowledgeBase(
            chroma_host=os.getenv("CHROMA_HOST", "localhost"),
            chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
            chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "./data/chroma"),
        )
        if kb.doc_count == 0:
            kb._load_default_docs()
        search_fn = kb.search_async

    llm_client = _build_anthropic_client()
    llm_model = os.getenv("ANTHROPIC_MODEL") or "claude-sonnet-4-20250514"

    rewrite_fn = None
    if not args.no_rewrite:
        if llm_client is None:
            print("提示：未检测到 ANTHROPIC_API_KEY，自动跳过 Query 改写（仅保留原始查询）。", file=sys.stderr)
        else:
            async def _rewrite(query: str, n: int) -> List[str]:
                sub_q, _, _, _ = await default_llm_rewrite_query(llm_client, llm_model, query, n=n)
                return sub_q

            rewrite_fn = _rewrite

    reranker_names = [x.strip() for x in (args.rerankers or "").split(",") if x.strip()]
    rerankers = build_rerankers_from_names(
        reranker_names,
        llm_client=llm_client,
        llm_model=llm_model,
        llm_preview_char_limit=args.llm_preview_chars,
        jev_mode=args.jev_mode,
    )

    trace_store = TraceStore(path=args.traces_out) if args.traces_out else None

    evaluator = RAGEvaluator(
        search_fn=search_fn,
        rewrite_fn=rewrite_fn,
        rerankers=rerankers,
        top_k=args.top_k,
        recall_k=max(args.recall_k, args.top_k),
        enable_rewrite=not args.no_rewrite,
        trace_store=trace_store,
    )

    def _progress(done: int, total: int, case_id: str) -> None:
        print(f"[{done:>3}/{total}] 完成 {case_id}", flush=True)

    try:
        report = await evaluator.evaluate_suite(
            cases,
            suite_name=suite_name,
            suite_description=suite_desc,
            concurrency=args.concurrency,
            progress_cb=_progress,
        )
    finally:
        for rr in rerankers:
            await rr.aclose()
        if llm_client is not None and hasattr(llm_client, "close"):
            try:
                await llm_client.close()
            except Exception:
                pass

    out_json = save_rag_report(report, args.output)
    out_html = export_rag_dashboard_html(report, args.html)
    _print_report_summary(report)
    print(f"报告 JSON: {out_json.resolve()}")
    print(f"白皮书 HTML: {out_html.resolve()}")
    return 0


def _run_longdoc_ingest(args: argparse.Namespace) -> int:
    docs = load_long_documents_from_dir(args.input_dir)
    if not docs:
        print(f"错误：在 {args.input_dir} 下未找到受支持的长文档（.md/.txt/.json/.pdf/.docx）。", file=sys.stderr)
        return 1

    kb = LongDocKnowledgeBase(
        chroma_path=args.chroma_path,
        collection_name=args.collection,
    )
    if args.reset:
        kb.reset_collection()

    stats = kb.add_documents(docs)
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    if args.suite_out:
        draft = generate_longdoc_suite_draft(
            docs,
            target_cases=args.target_cases,
            suite_name=pathlib.Path(args.suite_out).stem,
        )
        out_path = pathlib.Path(args.suite_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(draft, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已生成长文档金标测试集草稿（{len(draft['cases'])} 题）: {out_path.resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evaluation.cli", description="EchoMind 评测命令行工具")
    sub = parser.add_subparsers(dest="command", required=True)

    # rag 子命令
    p_rag = sub.add_parser("rag", help="运行独立 RAG 三阶段评测（含 Stage 3 三方重排横评）")
    p_rag.add_argument("--suite", default="data/eval/suites/rag_retrieval_v1.json", help="RAG 金标测试集路径")
    p_rag.add_argument("--rerankers", default="llm,rerank,laya", help="逗号分隔的 Stage 3 重排器列表：llm,rerank,laya,jev")
    p_rag.add_argument("--top-k", type=int, default=5, help="最终评估 Top-K（默认 5）")
    p_rag.add_argument("--recall-k", type=int, default=5, help="每条子查询召回数量（默认 5）")
    p_rag.add_argument("--limit", type=int, default=0, help="仅评测前 N 题（0 表示全部）")
    p_rag.add_argument("--concurrency", type=int, default=2, help="题目并发度（默认 2）")
    p_rag.add_argument("--no-rewrite", action="store_true", help="跳过 LLM Query 改写（离线/省额度调试用）")
    p_rag.add_argument("--llm-preview-chars", type=int, default=200, help="LLM 重排截断字数（默认 200 作为 Before 基线）")
    p_rag.add_argument("--jev-mode", default=None, choices=["score", "noul", "both"], help="覆盖 JEV_MODE（默认读环境变量 score）")
    p_rag.add_argument("--kb-mode", default="default", choices=["default", "longdoc"], help="default=27篇短卡片库，longdoc=独立长文档库")
    p_rag.add_argument("--longdoc-chroma-path", default="data/chroma_longdoc", help="独立长文档 Chroma 路径")
    p_rag.add_argument("--longdoc-collection", default="rag_eval_longdoc_v1", help="独立长文档 Collection 名称")
    p_rag.add_argument("--offline-from-traces", default="", help="从指定 traces.jsonl 离线回放评测（不调用线上模型）")
    p_rag.add_argument("--augment-report", default="", help="在已有报告与对应 Trace 的同一 Stage 2 候选池上增量补跑指定重排器")
    p_rag.add_argument("--traces-in", default="", help="配合 --augment-report 使用的输入 traces.jsonl 路径")
    p_rag.add_argument("--traces-out", default="data/traces/rag_eval_traces.jsonl", help="本次评测 Trace 落盘路径")
    p_rag.add_argument("--output", default="data/eval/rag_reports/latest.json", help="输出 JSON 报告路径")
    p_rag.add_argument("--html", default="data/eval/rag_reports/rag_dashboard.html", help="输出离线白皮书 HTML 路径")

    # longdoc-ingest 子命令
    p_ld = sub.add_parser("longdoc-ingest", help="将 20 万字训练长文档导入独立隔离 Chroma 集合并生成测试集草稿")
    p_ld.add_argument("--input-dir", default="data/eval/long_docs", help="存放长文档的目录")
    p_ld.add_argument("--chroma-path", default="data/chroma_longdoc", help="隔离 Chroma 持久化目录")
    p_ld.add_argument("--collection", default="rag_eval_longdoc_v1", help="隔离 Collection 名称")
    p_ld.add_argument("--reset", action="store_true", help="导入前先清空重建隔离集合")
    p_ld.add_argument("--suite-out", default="data/eval/suites/rag_longdoc_v1.json", help="同步生成测试集草稿路径")
    p_ld.add_argument("--target-cases", type=int, default=50, help="抽样生成测试题数量（建议 40~60）")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "rag":
        return asyncio.run(_run_rag_eval(args))
    if args.command == "longdoc-ingest":
        return _run_longdoc_ingest(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
