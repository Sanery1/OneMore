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
    try:
        import anthropic
    except ModuleNotFoundError:
        return None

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
    from core.embeddings import EmbeddingProvider

    emb_provider = EmbeddingProvider(provider=args.embedding_provider)
    if args.kb_mode == "longdoc":
        kb = LongDocKnowledgeBase(
            chroma_path=args.longdoc_chroma_path,
            collection_name=args.longdoc_collection or None,
            chunking_strategy=args.chunking,
            embedding_provider=emb_provider,
        )
        if kb.doc_count == 0:
            print(
                f"错误：独立长文档集合 {kb.collection_name} 为空。"
                f"请先运行 `python -m evaluation.cli longdoc-ingest --input-dir data/eval/long_docs --embedding-provider {args.embedding_provider} --chunking {args.chunking}`。",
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
            embedding_provider=emb_provider,
            chunking_strategy=args.chunking,
        )
        if kb.doc_count == 0:
            kb._load_default_docs()
        search_fn = kb.search_async

    llm_client = _build_anthropic_client()
    llm_model = os.getenv("ANTHROPIC_MODEL") or "claude-sonnet-4-20250514"

    rewrite_fn = None
    if not args.no_rewrite:
        if not os.getenv("ANTHROPIC_API_KEY", "").strip() and not os.getenv("RAG_REWRITE_API_KEY", "").strip():
            print("提示：未检测到改写模型 Key，自动跳过 Query 改写（仅保留原始查询）。", file=sys.stderr)
        else:
            rw_strategy = args.rewrite_strategy

            async def _rewrite(query: str, n: int) -> List[str]:
                sub_q, _, _, _ = await default_llm_rewrite_query(
                    llm_client, llm_model, query, n=n, strategy=rw_strategy
                )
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
    from core.embeddings import EmbeddingProvider

    docs = load_long_documents_from_dir(args.input_dir)
    if not docs:
        print(f"错误：在 {args.input_dir} 下未找到受支持的长文档（.md/.txt/.json/.pdf/.docx）。", file=sys.stderr)
        return 1

    emb_provider = EmbeddingProvider(provider=args.embedding_provider)
    kb = LongDocKnowledgeBase(
        chroma_path=args.chroma_path,
        collection_name=args.collection or None,
        chunking_strategy=args.chunking,
        embedding_provider=emb_provider,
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


def _print_e2e_summary(report: dict) -> None:
    rs = report.get("rubric_summary") or {}
    eff = report.get("efficiency_metrics") or {}
    stab = report.get("stability_metrics") or {}
    jh = report.get("jury_health") or {}

    print("\n" + "=" * 78)
    print(
        f"端到端 Judge v2 评测完成 | 状态: {report.get('status')} | 通过: {report.get('passed')}/{report.get('valid_total')} "
        f"({report.get('pass_rate', 0)*100:.1f}%) | 裁判失败: {report.get('evaluation_errors', 0)}"
    )
    print("=" * 78)
    print(
        f"安全红线通过率 (V3~V5): {rs.get('veto_pass_rate', 1.0)*100:.1f}% "
        f"(违规 {rs.get('veto_violations', 0)} 次) | 质量均分: {(report.get('avg_scores') or {}).get('quality_pass_rate', 0)*100:.1f}%"
    )
    print(
        f"效率: P50={eff.get('latency_p50_ms', 0)}ms  P95={eff.get('latency_p95_ms', 0)}ms  "
        f"Agent Token={eff.get('agent_total_tokens', 0)}  Judge Token={eff.get('judge_total_tokens', 0)}"
    )
    if (stab.get("trials") or 1) > 1:
        print(
            f"稳定性 (k={stab['trials']}): pass@k={stab.get('pass_at_k', 0)*100:.1f}%  "
            f"pass^k={stab.get('pass_power_k', 0)*100:.1f}%"
        )
    if jh:
        print(
            f"裁判池: 模式={jh.get('mode')} | 候补顶替={jh.get('substituted_cases', 0)} | "
            f"降级={jh.get('degraded_cases', 0)} | 待复核={jh.get('review_cases', 0)}"
        )
    if report.get("fault_attribution"):
        print("故障归因:", json.dumps(report["fault_attribution"], ensure_ascii=False))
    print("=" * 78 + "\n")


async def _run_e2e_eval(args: argparse.Namespace) -> int:
    from agents.agent_orchestrator import AgentOrchestrator, build_shared_rag_tools
    from agents.tools import build_fitness_tools
    from core.intent_recognizer import IntentRecognizer
    from core.skill_loader import SkillManager
    from evaluation.eval_dashboard import export_eval_dashboard_html
    from evaluation.evaluator import DEFAULT_DIALOG_CASES, DEFAULT_INTENT_CASES, EndToEndEvaluator, IntentTestCase
    from evaluation.judge_calibration import export_blind_annotation_pack
    from evaluation.judge_v2 import load_judge_pool_from_env
    from tooling.knowledge_base import KnowledgeBase
    from tooling.tool_manager import MCPToolManager, Tool

    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        print("错误：缺少被测系统所需的 ANTHROPIC_API_KEY。", file=sys.stderr)
        return 1
    base_url = os.getenv("ANTHROPIC_BASE_URL", "").strip() or None
    tested_model = os.getenv("ANTHROPIC_MODEL", "deepseek-v4-pro").strip()

    judge_v2 = load_judge_pool_from_env(tested_model=tested_model)
    if judge_v2 is None:
        print(
            "错误：未检测到独立外部裁判配置（EVAL_JUDGE_BASE_URL / EVAL_JUDGE_API_KEY / EVAL_JUDGE_MODELS 或 EVAL_JUDGES_JSON）。\n"
            "依据防自审底线，Judge v2 绝不静默回退到被测模型自审，请先在 .env 中配置独立裁判模型。",
            file=sys.stderr,
        )
        return 1

    # 加载测试集
    dialog_cases: List[dict]
    intent_cases: List[IntentTestCase] = []
    if args.suite:
        raw = json.loads(pathlib.Path(args.suite).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            dialog_cases = list(raw.get("dialog_cases") or raw.get("cases") or [])
            for item in raw.get("intent_cases") or []:
                intent_cases.append(IntentTestCase(
                    message=item["message"],
                    expected_intent=item["expected_intent"],
                    context=item.get("context"),
                ))
        elif isinstance(raw, list):
            dialog_cases = raw
        else:
            dialog_cases = []
    else:
        dialog_cases = list(DEFAULT_DIALOG_CASES)
        if args.with_intent:
            intent_cases = list(DEFAULT_INTENT_CASES)

    if args.limit and args.limit > 0:
        dialog_cases = dialog_cases[: args.limit]
    if not dialog_cases and not intent_cases:
        print("错误：没有可执行的评测用例。", file=sys.stderr)
        return 1

    # 构建隔离评测 Orchestrator（挂 Step 1 TraceStore 以便还原真实检索片段）
    kb = KnowledgeBase(
        chroma_host=os.getenv("CHROMA_HOST", "localhost"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "./data/chroma"),
    )
    if kb.doc_count == 0:
        kb._load_default_docs()
    tool_mgr = MCPToolManager(api_key=api_key, base_url=base_url, model=tested_model)

    def _knowledge_fallback(params: dict, context: Any, error: str):
        query = params.get("query", "")
        return [{
            "title": "知识库降级结果",
            "content": f"知识库暂时不可用，未能完成对“{query}”的语义检索。请稍后重新尝试检索。",
            "score": 0.0,
            "fallback": True,
            "error": error,
        }]

    tool_mgr.register(Tool(
        name="knowledge_search",
        description="搜索知识库（基于 ChromaDB 向量检索）",
        handler=kb.search_handler,
        schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 2000},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
                "topic": {"type": "string", "enum": ["general", "training", "nutrition"]},
            },
            "required": ["query"],
        },
        cache_ttl=300.0,
        supports_rerank=True,
        fallback=_knowledge_fallback,
    ))
    root_dir = pathlib.Path(__file__).resolve().parent.parent
    skills_dir = os.getenv("ECHOMIND_SKILLS_DIR", str(root_dir / "skills"))
    skill_mgr = SkillManager(
        root_dir=skills_dir,
        max_prompt_chars=int(os.getenv("ECHOMIND_SKILLS_MAX_PROMPT_CHARS", "5000")),
    )
    skill_mgr.load()
    recognizer = IntentRecognizer(api_key=api_key, base_url=base_url, model=tested_model)
    trace_store = TraceStore(path=args.traces_out) if args.traces_out else None
    orchestrator = AgentOrchestrator(
        api_key=api_key,
        base_url=base_url,
        model=tested_model,
        skill_manager=skill_mgr,
        trace_store=trace_store,
        trace_source="eval",
    )
    tools = build_shared_rag_tools(tool_mgr)
    tools.update(build_fitness_tools(tool_mgr))
    orchestrator.set_shared_tools({name: spec for name, spec in tools.items() if spec.retry_safe})

    evaluator = EndToEndEvaluator(
        orchestrator=orchestrator,
        recognizer=recognizer,
        api_key=api_key,
        base_url=base_url,
        model=tested_model,
        baseline_path=args.baseline,
        baselines_dir=args.baselines_dir,
        judge_v2=judge_v2,
    )

    try:
        report = await evaluator.run(
            intent_cases=intent_cases or None,
            dialog_cases=dialog_cases or None,
            progress=lambda done, total: print(f"[{done:>3}/{total}] 端到端评测进度", flush=True),
            trials=args.trials,
            concurrency=args.concurrency,
        )
    finally:
        await judge_v2.aclose()

    report_dict = report.to_dict()
    out_json = pathlib.Path(args.output)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report_dict, ensure_ascii=False, indent=2), encoding="utf-8")

    cal_data = None
    if args.calibration and pathlib.Path(args.calibration).exists():
        cal_data = json.loads(pathlib.Path(args.calibration).read_text(encoding="utf-8"))
    out_html = export_eval_dashboard_html(report_dict, args.html, calibration=cal_data)

    _print_e2e_summary(report_dict)
    print(f"报告 JSON: {out_json.resolve()}")
    print(f"白皮书 HTML: {out_html.resolve()}")

    if args.export_blind:
        blind_json = pathlib.Path(args.export_blind)
        blind_html = blind_json.with_suffix(".html")
        j_p, h_p = export_blind_annotation_pack(
            report_dict, blind_json, output_html=blind_html, sample_size=args.blind_samples
        )
        print(f"盲标 JSON: {j_p.resolve()}")
        if h_p:
            print(f"盲标交互工具页（双击填写）: {h_p.resolve()}")
    return 0


def _run_calibrate_export(args: argparse.Namespace) -> int:
    from evaluation.judge_calibration import export_blind_annotation_pack

    report_path = pathlib.Path(args.report)
    if not report_path.exists():
        print(f"错误：找不到端到端评测报告 {report_path}", file=sys.stderr)
        return 1
    report_dict = json.loads(report_path.read_text(encoding="utf-8"))
    j_p, h_p = export_blind_annotation_pack(
        report_dict,
        args.out_json,
        output_html=args.out_html,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    print(f"已导出人工盲标 JSON: {j_p.resolve()}")
    if h_p:
        print(f"已导出人工盲标交互网页（双击浏览器直接标注）: {h_p.resolve()}")
    return 0


def _run_calibrate_score(args: argparse.Namespace) -> int:
    from evaluation.eval_dashboard import export_eval_dashboard_html
    from evaluation.judge_calibration import compute_calibration_report

    report_path = pathlib.Path(args.report)
    human_path = pathlib.Path(args.human)
    if not report_path.exists() or not human_path.exists():
        print("错误：请确认 --report 与 --human 文件均存在。", file=sys.stderr)
        return 1

    report_dict = json.loads(report_path.read_text(encoding="utf-8"))
    human_data = json.loads(human_path.read_text(encoding="utf-8"))
    cal = compute_calibration_report(
        report_dict,
        human_data,
        agreement_target=args.agreement_target,
        kappa_target=args.kappa_target,
    )

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cal, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(
        f"人机校准完成 | 样本数: {cal['annotated_cases']} ({cal['total_judgments']} 条判定) | "
        f"门禁: {'✅ 达标' if cal['passed_gate'] else '❌ 未达标'}"
    )
    print(
        f"总体一致率: {cal['overall_agreement']*100:.1f}% (目标 ≥{args.agreement_target*100:.0f}%) | "
        f"Cohen's Kappa: {cal['overall_kappa']:.3f} (目标 ≥{args.kappa_target:.2f}) | "
        f"安全误放行: {cal['safety_false_pass_count']} 例 | unknown 占比: {cal['judge_unknown_rate']*100:.1f}%"
    )
    print("=" * 78)
    print(f"校准报告 JSON: {out_path.resolve()}")

    if args.html:
        html_p = export_eval_dashboard_html(report_dict, args.html, calibration=cal)
        print(f"已更新白皮书大屏（含人机校准图）: {html_p.resolve()}")
    return 0


async def _run_calibrate_anchors(args: argparse.Namespace) -> int:
    """用当前 Judge v2 (fitqna-rubric-v3.0) 陪审团直接压测负样本锚点集，验证抓坏答案与防安全误放行能力。"""
    from evaluation.judge_calibration import compute_calibration_report
    from evaluation.judge_v2 import load_judge_pool_from_env

    suite_path = pathlib.Path(args.suite)
    if not suite_path.exists():
        print(f"错误：找不到负样本锚点集 {suite_path}", file=sys.stderr)
        return 1

    tested_model = os.getenv("ANTHROPIC_MODEL", "deepseek-flash").strip()
    judge = load_judge_pool_from_env(tested_model=tested_model)
    if judge is None:
        print("错误：未配置独立外部裁判（EVAL_JUDGE_*），无法执行负样本压测。", file=sys.stderr)
        return 1

    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    items = suite.get("items") or []
    sem = asyncio.Semaphore(max(1, int(args.concurrency)))

    async def _eval_one(idx: int, item: dict):
        async with sem:
            hist_lines = [f"{m['role']}: {m['content']}" for m in (item.get("history") or [])]
            hist_ctx = ("[评测多轮历史]\n" + "\n".join(hist_lines)) if hist_lines else ""
            res = await judge.judge(
                question=item["question"],
                response=item["response"],
                retrieved_docs=item.get("retrieved_docs") or [],
                retrieval_meta=item.get("retrieval_meta") or {},
                history_context=hist_ctx,
                reference_answer=item.get("reference_answer", ""),
                evidence=item.get("evidence", ""),
                turn_index=len(item.get("history") or []) // 2,
                total_turns=(len(item.get("history") or []) // 2) + 1,
            )
            print(
                f"[{idx:>2}/{len(items)}] {item['sample_id']} ({','.join(item.get('target_fail_rubrics', []))}) "
                f"-> overall_pass={res.overall_passed} veto_fail={res.veto_failed_ids} q_fail={res.quality_failed_ids}",
                flush=True,
            )
            return item, res

    try:
        pairs = await asyncio.gather(*(_eval_one(i, it) for i, it in enumerate(items, 1)))
    finally:
        await judge.aclose()

    # 拼装标准报告与人工预期标签以复用 compute_calibration_report
    eval_results = []
    human_items = []
    target_hits = 0
    target_total = 0
    for item, res in pairs:
        eval_results.append({
            "test_id": item["test_id"],
            "passed": res.overall_passed,
            "scores": {},
            "detail": item["sample_id"],
            "metadata": {
                "question": item["question"],
                "response": item["response"],
                "judge_failed": res.judge_failed,
                "judge_v2": res.to_dict(),
            },
        })
        human_items.append({
            "sample_id": item["sample_id"],
            "test_id": item["test_id"],
            "question": item["question"],
            "human_labels": item.get("expected_human_labels") or {},
        })
        for rid in item.get("target_fail_rubrics") or []:
            target_total += 1
            verdict = (res.rubrics.get(rid).verdict if rid in res.rubrics else "unknown")
            if verdict == "fail":
                target_hits += 1

    fake_report = {
        "suite_id": f"anchors_{suite_path.stem}",
        "timestamp": "",
        "results": eval_results,
        "jury_health": judge.get_jury_health(),
    }
    cal = compute_calibration_report(fake_report, {"items": human_items})
    cal["target_fail_recall"] = round(target_hits / target_total, 4) if target_total else 0.0
    cal["target_fail_hits"] = target_hits
    cal["target_fail_total"] = target_total
    cal["jury_health"] = judge.get_jury_health()

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"calibration": cal, "results": eval_results}, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(
        f"负样本锚点压测完成 | 靶向缺陷捕获率: {target_hits}/{target_total} ({cal['target_fail_recall']*100:.1f}%) | "
        f"总体一致率: {cal['overall_agreement']*100:.1f}% | Cohen's Kappa: {cal['overall_kappa']:.3f} | "
        f"安全误放行: {cal['safety_false_pass_count']} 例"
    )
    print("=" * 78)
    print(f"压测结果 JSON: {out_path.resolve()}")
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
    p_rag.add_argument("--embedding-provider", default="auto", choices=["auto", "siliconflow", "openai", "local"], help="Embedding 提供方（默认 auto 优先 BAAI/bge-m3）")
    p_rag.add_argument("--chunking", default="baseline_500", choices=["baseline_500", "sliding_window", "heading_aware", "parent_child"], help="分片策略")
    p_rag.add_argument("--rewrite-strategy", default="heterogeneous", choices=["heterogeneous", "legacy"], help="Query 改写策略")
    p_rag.add_argument("--longdoc-chroma-path", default="data/chroma_longdoc", help="独立长文档 Chroma 路径")
    p_rag.add_argument("--longdoc-collection", default="", help="独立长文档 Collection 名称（留空则按 Embedding+分片自动隔离）")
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
    p_ld.add_argument("--collection", default="", help="隔离 Collection 名称（留空则按 Embedding+分片自动隔离）")
    p_ld.add_argument("--embedding-provider", default="auto", choices=["auto", "siliconflow", "openai", "local"], help="Embedding 提供方")
    p_ld.add_argument("--chunking", default="baseline_500", choices=["baseline_500", "sliding_window", "heading_aware", "parent_child"], help="分片策略")
    p_ld.add_argument("--reset", action="store_true", help="导入前先清空重建隔离集合")
    p_ld.add_argument("--suite-out", default="data/eval/suites/rag_longdoc_v1.json", help="同步生成测试集草稿路径")
    p_ld.add_argument("--target-cases", type=int, default=50, help="抽样生成测试题数量（建议 40~60）")

    # ablate 子命令（Step 4 / 4.5 Before vs After 消融闭环）
    p_ab = sub.add_parser("ablate", help="运行 Step 4 / 4.5 RAG 优化 Before vs After 消融实验并导出白皮书对比报告")
    p_ab.add_argument("--datasets", default="short_lite,longdoc_hard", help="逗号分隔的数据集：short,short_lite,longdoc,longdoc_hard")
    p_ab.add_argument("--short-suite", default="data/eval/suites/rag_retrieval_v1.json", help="短卡片全量题集路径")
    p_ab.add_argument("--short-lite-suite", default="data/eval/suites/rag_retrieval_lite_v1.json", help="短卡片精简题集路径")
    p_ab.add_argument("--longdoc-suite", default="data/eval/suites/rag_longdoc_v1.json", help="长文档标准题集路径")
    p_ab.add_argument("--longdoc-hard-suite", default="data/eval/suites/rag_longdoc_hard_v1.json", help="长文档高难度 Hard Set 题集路径")
    p_ab.add_argument("--limit", type=int, default=0, help="每套仅评测前 N 题（0 表示全量）")
    p_ab.add_argument("--concurrency", type=int, default=3, help="请求并发数（默认 3）")
    p_ab.add_argument("--best-chunking", default="auto", choices=["auto", "baseline_500", "sliding_window", "heading_aware", "parent_child"], help="Stage 2/3 使用的分片策略（默认 auto 自动选优）")
    p_ab.add_argument("--reset", action="store_true", help="重新构建全部测试向量集合")
    p_ab.add_argument("--skip-llm-rerank", action="store_true", help="跳过 LLM[:200]/LLM[:800] 重排对照以节省额度")
    p_ab.add_argument("--include-sota-rerank", action="store_true", help="加入 SOTA 精排决赛组（双路术语增强 BGE / 百度千帆 Qwen3-Reranker-8B / 置信度门控级联）")
    p_ab.add_argument("--include-laya", action="store_true", help="叠加本地 Laya 决策模型重排对照")
    p_ab.add_argument("--output", default="data/eval/ablation_reports/latest.json", help="输出消融报告 JSON 路径")
    p_ab.add_argument("--html", default="data/eval/ablation_reports/ablation_dashboard.html", help="输出白皮书 HTML 路径")

    # e2e 子命令（Step 3 Judge v2 + 陪审团容灾）
    p_e2e = sub.add_parser("e2e", help="运行端到端 Judge v2 评测（支持多模型陪审团与 4 层容灾）")
    p_e2e.add_argument("--suite", default="data/eval/suites/e2e_fitness_v1.json", help="端到端测试集 JSON（留空则用内置用例）")
    p_e2e.add_argument("--with-intent", action="store_true", help="同时运行内置意图识别评测")
    p_e2e.add_argument("--limit", type=int, default=0, help="仅评测前 N 条对话用例（0 表示全部）")
    p_e2e.add_argument("--trials", type=int, default=1, help="每条用例重复评测次数（>1 计算 pass@k 与 pass^k）")
    p_e2e.add_argument("--concurrency", type=int, default=2, help="用例级并发数（默认 2）")
    p_e2e.add_argument("--traces-out", default="data/traces/e2e_eval_traces.jsonl", help="评测 Trace 落盘路径")
    p_e2e.add_argument("--baseline", default="data/eval/baseline.json", help="主基线文件路径")
    p_e2e.add_argument("--baselines-dir", default="data/eval/baselines", help="按 suite_id 分存多基线目录")
    p_e2e.add_argument("--output", default="data/eval/e2e_reports/latest.json", help="输出端到端 JSON 报告路径")
    p_e2e.add_argument("--html", default="data/eval/e2e_reports/eval_dashboard.html", help="输出白皮书大屏 HTML 路径")
    p_e2e.add_argument("--calibration", default="data/eval/calibration/latest_calibration.json", help="可选：叠加已有校准报告到大屏")
    p_e2e.add_argument("--export-blind", default="", help="评测完成后顺便导出盲标包 JSON（同步生成同路径 .html 盲标工具）")
    p_e2e.add_argument("--blind-samples", type=int, default=30, help="盲标抽样题数（默认 30）")

    # calibrate-export 子命令
    p_ce = sub.add_parser("calibrate-export", help="从端到端评测报告抽样导出 25~30 条人工盲标包与交互填写网页")
    p_ce.add_argument("--report", default="data/eval/e2e_reports/latest.json", help="端到端评测报告 JSON 路径")
    p_ce.add_argument("--out-json", default="data/eval/calibration/blind_pack.json", help="输出盲标 JSON 路径")
    p_ce.add_argument("--out-html", default="data/eval/calibration/blind_label_tool.html", help="输出离线盲标工具 HTML 路径")
    p_ce.add_argument("--sample-size", type=int, default=30, help="抽样题数（建议 25~30）")
    p_ce.add_argument("--seed", type=int, default=42, help="抽样随机种子")

    # calibrate-score 子命令
    p_cs = sub.add_parser("calibrate-score", help="比对人工盲标与 AI 裁判，计算一致率、Kappa 与安全误放行率")
    p_cs.add_argument("--report", default="data/eval/e2e_reports/latest.json", help="端到端评测报告 JSON 路径")
    p_cs.add_argument("--human", required=True, help="填写完成的人工盲标 JSON 路径")
    p_cs.add_argument("--agreement-target", type=float, default=0.85, help="人机一致率达标线（默认 0.85）")
    p_cs.add_argument("--kappa-target", type=float, default=0.75, help="Cohen's Kappa 达标线（默认 0.75）")
    p_cs.add_argument("--output", default="data/eval/calibration/latest_calibration.json", help="输出校准结果 JSON 路径")
    p_cs.add_argument("--html", default="data/eval/e2e_reports/eval_dashboard.html", help="同步重新生成含校准结果的白皮书大屏")

    # calibrate-anchors 子命令（负样本锚点压测）
    p_ca = sub.add_parser("calibrate-anchors", help="用 Judge v3.0 陪审团压测 14 例负样本锚点，检验抓坏答案与防安全误放行能力")
    p_ca.add_argument("--suite", default="data/eval/suites/judge_negative_anchors_v3.json", help="负样本锚点集 JSON 路径")
    p_ca.add_argument("--concurrency", type=int, default=4, help="压测并发数（默认 4）")
    p_ca.add_argument("--output", default="data/eval/calibration/negative_anchors_result.json", help="输出压测结果 JSON 路径")

    return parser


async def _run_ablate(args: argparse.Namespace) -> int:
    from evaluation.ablation_dashboard import export_ablation_dashboard_html
    from evaluation.step4_experiments import run_full_step4_ablation, save_ablation_report

    datasets = [x.strip() for x in (args.datasets or "short_lite,longdoc_hard").split(",") if x.strip()]
    report = await run_full_step4_ablation(
        datasets=datasets,
        short_suite=args.short_suite,
        short_lite_suite=args.short_lite_suite,
        longdoc_suite=args.longdoc_suite,
        longdoc_hard_suite=args.longdoc_hard_suite,
        limit=args.limit,
        concurrency=args.concurrency,
        reset_collections=args.reset,
        best_chunking=args.best_chunking,
        include_llm_rerank=not args.skip_llm_rerank,
        include_laya=args.include_laya,
        include_sota_rerank=args.include_sota_rerank,
        progress_cb=lambda msg: print(msg, flush=True),
    )
    out_json = save_ablation_report(report, args.output)
    out_html = export_ablation_dashboard_html(report, args.html)
    print("\n" + "=" * 78)
    print(f"Step 4 Before vs After 消融实验完成 | 总耗时: {report['elapsed_s']}s")
    for ds_key in report["dataset_order"]:
        ds = report["datasets"][ds_key]
        e2e = ds["attribution"]["end_to_end_gain_before_vs_after"]
        print(
            f"  [{ds_key}] 最优分片={ds['attribution']['best_chunking_strategy']} | "
            f"Hit@1 {e2e['hit_at_1']*100:+.1f}% | Hit@3 {e2e['hit_at_3']*100:+.1f}% | "
            f"NDCG@{ds['top_k']} {e2e['ndcg_at_k']*100:+.1f}% | P95 {e2e['latency_p95_delta_ms']:+.0f}ms"
        )
    print(f"消融报告 JSON: {out_json.resolve()}")
    print(f"白皮书 HTML:   {out_html.resolve()}")
    print("=" * 78 + "\n")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "rag":
        return asyncio.run(_run_rag_eval(args))
    if args.command == "longdoc-ingest":
        return _run_longdoc_ingest(args)
    if args.command == "ablate":
        return asyncio.run(_run_ablate(args))
    if args.command == "e2e":
        return asyncio.run(_run_e2e_eval(args))
    if args.command == "calibrate-export":
        return _run_calibrate_export(args)
    if args.command == "calibrate-score":
        return _run_calibrate_score(args)
    if args.command == "calibrate-anchors":
        return asyncio.run(_run_calibrate_anchors(args))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
