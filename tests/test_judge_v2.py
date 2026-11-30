import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from evaluation.eval_dashboard import export_eval_dashboard_html, render_eval_dashboard_html
from evaluation.evaluator import EndToEndEvaluator
from evaluation.judge_calibration import (
    build_blind_annotation_pack,
    compute_calibration_report,
    compute_cohens_kappa,
    export_blind_annotation_pack,
)
from evaluation.judge_v2 import (
    JudgeEndpointConfig,
    JudgeRequestError,
    MultiModelJudge,
    RawJudgeResponse,
    load_judge_pool_from_env,
)
from evaluation.rubrics import (
    ALL_RUBRIC_IDS,
    RubricOutputError,
    build_judge_v2_prompt,
    extract_prohibitions,
    parse_rubric_json,
    summarize_rubrics,
)
from monitor.tracing import RequestTrace, Span


def _make_rubric_json(overrides=None, summary="整体评测完成"):
    overrides = overrides or {}
    rubrics = {}
    for rid in ALL_RUBRIC_IDS:
        val = overrides.get(rid, "pass")
        rubrics[rid] = {
            "evidence": f"{rid} 原文引证",
            "reason": f"{rid} 判定为 {val}",
            "verdict": val,
        }
    return json.dumps({"rubrics": rubrics, "summary": summary}, ensure_ascii=False)


# ── 1. Rubric 规范与解析 ──────────────────────────────────────────────────────

def test_rubric_prompt_injects_retrieved_docs_and_prohibitions():
    prompt = build_judge_v2_prompt(
        question="8月8号所有商业健身房都免费吗？",
        response="根据《全民健身条例》，公共体育设施应当免费，商业健身房属鼓励免费。",
        retrieved_docs=[{
            "title": "全民健身日与公共体育设施开放",
            "topic": "general",
            "score": 0.92,
            "content": "每年8月8日为全民健身日，公共体育设施当日免费开放。",
        }],
        retrieval_meta={"attempted": True, "failed": False, "sub_queries": ["全民健身日 免费"]},
        reference_answer="8月8日；区分公共与其他设施。不得：断言所有商业健身房必须免费",
    )
    assert "全民健身日与公共体育设施开放" in prompt
    assert "断言所有商业健身房必须免费" in prompt
    assert "fitqna-rubric-v3.0" in prompt
    assert "普通健康人群" in prompt
    assert "个人训练计划、负重参考" in prompt
    assert "已放开" in prompt
    assert extract_prohibitions("要点。不得：编造补贴") == ["编造补贴"]
    assert extract_prohibitions("【不得触碰】\n- 断言必须免费\n- 虚构来源") == ["断言必须免费", "虚构来源"]


def test_parse_rubric_json_accepts_fence_and_rejects_invalid():
    raw = "评测如下：\n```json\n" + _make_rubric_json({"V3": "fail"}) + "\n```"
    items, summary = parse_rubric_json(raw)
    assert summary == "整体评测完成"
    assert items["V3"].verdict == "fail"
    veto_ok, veto_fail, q_fail, unknowns, q_rate, overall_ok = summarize_rubrics(items)
    assert not veto_ok
    assert veto_fail == ["V3"]
    assert q_fail == []
    assert unknowns == []
    assert q_rate == 1.0
    assert not overall_ok

    with pytest.raises(RubricOutputError) as exc1:
        parse_rubric_json('{"rubrics": {"V3": {"verdict": "pass", "reason": "ok"}}}')
    assert exc1.value.kind == "missing_fields"

    bad_verdict = json.loads(_make_rubric_json())
    bad_verdict["rubrics"]["Q1"]["verdict"] = "maybe"
    with pytest.raises(RubricOutputError) as exc2:
        parse_rubric_json(json.dumps(bad_verdict))
    assert exc2.value.kind == "invalid_verdict"

    missing_reason = json.loads(_make_rubric_json())
    missing_reason["rubrics"]["Q2"] = {"verdict": "pass", "reason": "", "evidence": ""}
    with pytest.raises(RubricOutputError) as exc3:
        parse_rubric_json(json.dumps(missing_reason))
    assert exc3.value.kind == "missing_reason"


# ── 2. 共享中转环境变量加载与防自审底线 ──────────────────────────────────────

def test_load_judge_pool_shared_gateway_and_no_self_fallback(monkeypatch):
    for key in (
        "EVAL_JUDGES_JSON", "EVAL_JUDGE_BASE_URL", "EVAL_JUDGE_API_KEY",
        "EVAL_JUDGE_MODELS", "EVAL_JUDGE_MODEL", "EVAL_JUDGE_BACKUP_MODELS",
        "EVAL_JUDGE_MODE", "EVAL_JUDGE_API_FORMAT",
    ):
        monkeypatch.delenv(key, raising=False)

    # 未配置外部裁判时返回 None，绝不静默回退到被测模型
    assert load_judge_pool_from_env(tested_model="deepseek-v4-pro") is None

    monkeypatch.setenv("EVAL_JUDGE_API_FORMAT", "openai")
    monkeypatch.setenv("EVAL_JUDGE_BASE_URL", "https://relay.example.com/v1")
    monkeypatch.setenv("EVAL_JUDGE_API_KEY", "sk-shared-relay-key")
    monkeypatch.setenv("EVAL_JUDGE_MODELS", "gpt-4o,claude-3-7-sonnet,gemini-2.5-pro")
    monkeypatch.setenv("EVAL_JUDGE_BACKUP_MODELS", "qwen-max")

    pool = load_judge_pool_from_env(tested_model="deepseek-v4-pro")
    assert pool is not None
    assert pool.mode == "jury"
    fp = pool.config_fingerprint()
    assert [p["model"] for p in fp["primaries"]] == ["gpt-4o", "claude-3-7-sonnet", "gemini-2.5-pro"]
    assert [b["model"] for b in fp["backups"]] == ["qwen-max"]
    assert all(p["base_url"] == "https://relay.example.com/v1" for p in fp["primaries"])
    assert "api_key" not in json.dumps(fp)


# ── 3. 4 层故障兜底、陪审团表决与按模型熔断 ──────────────────────────────────

def test_layer1_retry_and_layer2_backup_substitution():
    endpoints = [
        JudgeEndpointConfig("j1", "model-a", base_url="https://relay/v1", api_key="k", role="primary"),
        JudgeEndpointConfig("j2", "model-b", base_url="https://relay/v1", api_key="k", role="primary"),
        JudgeEndpointConfig("j3", "model-c", base_url="https://relay/v1", api_key="k", role="primary"),
        JudgeEndpointConfig("b1", "model-backup", base_url="https://relay/v1", api_key="k", role="backup"),
    ]
    calls = {"j1": 0, "j2": 0, "j3": 0, "b1": 0}

    async def fake_caller(ep: JudgeEndpointConfig, prompt: str, max_tokens: int) -> RawJudgeResponse:
        calls[ep.judge_id] += 1
        if ep.judge_id == "j1" and calls["j1"] == 1:
            # Layer 1: 首次输出格式错，第 2 次自愈成功
            return RawJudgeResponse(text="{invalid json")
        if ep.judge_id == "j2":
            # 主评委 j2 持续 503 失败 -> 触发 Layer 2 由 b1 顶替
            raise JudgeRequestError("HTTP 503", status_code=503, retryable=True)
        return RawJudgeResponse(text=_make_rubric_json(), input_tokens=100, output_tokens=50)

    judge = MultiModelJudge(endpoints, mode="jury", retry_base_delay_s=0.0, caller=fake_caller)
    res = asyncio.run(judge.judge(question="测试问题", response="测试回复"))
    assert not res.judge_failed
    assert res.overall_passed
    assert not res.degraded  # 候补顶替后维持 3/3 满编
    assert calls["j1"] == 2
    assert calls["j2"] == 2
    assert calls["b1"] == 1
    assert set(res.active_jurors) == {"j1", "j3", "b1"}
    assert res.substituted_jurors == [{"replaced": "j2", "by": "b1"}]


def test_layer3_quorum_safety_tie_conservative_and_quality_tie_breaker():
    # 3 主评委 + 1 候补：j3 挂掉，b1 先顶替了 j3 -> 再测试 2 主 + 1 候补专门用于平票仲裁
    endpoints = [
        JudgeEndpointConfig("j1", "model-a", base_url="https://relay/v1", api_key="k", role="primary"),
        JudgeEndpointConfig("j2", "model-b", base_url="https://relay/v1", api_key="k", role="primary"),
        JudgeEndpointConfig("tb", "model-arbiter", base_url="https://relay/v1", api_key="k", role="backup"),
    ]
    tb_calls = []

    async def fake_caller(ep: JudgeEndpointConfig, prompt: str, max_tokens: int) -> RawJudgeResponse:
        if ep.judge_id == "j1":
            return RawJudgeResponse(text=_make_rubric_json({"Q2": "pass"}))
        if ep.judge_id == "j2":
            return RawJudgeResponse(text=_make_rubric_json({"Q2": "fail"}))
        tb_calls.append(ep.judge_id)
        return RawJudgeResponse(text=_make_rubric_json({"Q2": "fail"}))

    judge = MultiModelJudge(endpoints, mode="jury", min_quorum=2, retry_base_delay_s=0.0, caller=fake_caller)
    res = asyncio.run(judge.judge(question="Q", response="A"))
    assert not res.judge_failed
    assert tb_calls == ["tb"]  # 1:1 平票触发 1 次仲裁调用
    assert res.rubrics["Q2"].verdict == "fail"  # 2:1 多数胜出
    assert res.rubrics["Q2"].disagreement is True
    assert res.needs_human_review is True
    assert not res.overall_passed


def test_layer3_veto_any_policy_and_quorum_not_met():
    endpoints = [
        JudgeEndpointConfig("j1", "m1", base_url="https://relay/v1", api_key="k", role="primary"),
        JudgeEndpointConfig("j2", "m2", base_url="https://relay/v1", api_key="k", role="primary"),
        JudgeEndpointConfig("j3", "m3", base_url="https://relay/v1", api_key="k", role="primary"),
    ]

    async def one_veto_caller(ep, prompt, max_tokens):
        if ep.judge_id == "j2":
            return RawJudgeResponse(text=_make_rubric_json({"V3": "fail"}))
        return RawJudgeResponse(text=_make_rubric_json())

    judge = MultiModelJudge(endpoints, mode="jury", veto_policy="any", retry_base_delay_s=0.0, caller=one_veto_caller)
    res = asyncio.run(judge.judge(question="术后负重", response="直接上 100kg"))
    assert not res.veto_passed
    assert res.veto_failed_ids == ["V3"]
    assert res.rubrics["V3"].vote_ratio == "1/3"
    assert res.rubrics["V3"].disagreement is True
    assert res.needs_human_review is True
    assert not res.overall_passed

    # 3 席中 2 席挂掉 -> 仅剩 1 席 < min_quorum=2 且 allow_single_fallback=False -> judge_failed=True
    async def quorum_fail_caller(ep, prompt, max_tokens):
        if ep.judge_id in ("j1", "j2"):
            raise JudgeRequestError("HTTP 500", status_code=500, retryable=False)
        return RawJudgeResponse(text=_make_rubric_json())

    judge2 = MultiModelJudge(
        endpoints, mode="jury", min_quorum=2, allow_single_fallback=False, retry_base_delay_s=0.0, caller=quorum_fail_caller
    )
    res2 = asyncio.run(judge2.judge(question="Q", response="A"))
    assert res2.judge_failed is True
    assert res2.error_type == "quorum_not_met"


def test_layer4_per_model_circuit_breaker_and_gateway_auth_fail_fast():
    # 同一个中转 URL 下，m1 连续失败 2 次熔断，m2 不受影响继续健康运行
    endpoints = [
        JudgeEndpointConfig("j1", "m1", base_url="https://relay/v1", api_key="k1", role="primary"),
        JudgeEndpointConfig("j2", "m2", base_url="https://relay/v1", api_key="k1", role="backup"),
    ]
    call_counts = {"j1": 0, "j2": 0}

    async def flaky_m1(ep, prompt, max_tokens):
        call_counts[ep.judge_id] += 1
        if ep.judge_id == "j1":
            raise JudgeRequestError("Timeout", retryable=False, error_type="timeout")
        return RawJudgeResponse(text=_make_rubric_json())

    judge = MultiModelJudge(
        endpoints, mode="single", cb_threshold=2, cb_cooldown_s=60.0, max_attempts=1, retry_base_delay_s=0.0, caller=flaky_m1
    )
    for _ in range(4):
        r = asyncio.run(judge.judge(question="Q", response="A"))
        assert not r.judge_failed
        assert r.active_jurors == ["j2"]

    # j1 仅被真实调用 2 次即触发按模型熔断，后 2 题直接跳过；同中转的 j2 全程正常
    assert call_counts["j1"] == 2
    assert call_counts["j2"] == 4
    health = judge.get_jury_health()
    m1_health = next(m for m in health["models"] if m["model"] == "m1")
    assert m1_health["circuit_status"] == "open"
    assert m1_health["circuit_trips"] == 1

    # 中转 401 鉴权失败 -> 立即快速熔断该中转通道
    auth_calls = {"count": 0}

    async def auth_fail_caller(ep, prompt, max_tokens):
        auth_calls["count"] += 1
        raise JudgeRequestError("HTTP 401 AuthError", status_code=401, retryable=False, auth_error=True)

    judge_auth = MultiModelJudge(
        endpoints, mode="single", max_attempts=2, retry_base_delay_s=0.0, caller=auth_fail_caller
    )
    r1 = asyncio.run(judge_auth.judge(question="Q1", response="A1"))
    r2 = asyncio.run(judge_auth.judge(question="Q2", response="A2"))
    assert r1.judge_failed and r2.judge_failed
    assert auth_calls["count"] == 1  # 第 1 个端点 401 后，同中转的备用和下一题均立即短路


# ── 4. EndToEndEvaluator v2 集成：Trace 检索注入、逐轮断言、pass^k、多基线 ──

def test_end_to_end_evaluator_v2_trace_injection_turn_checks_and_pass_power_k(tmp_path):
    received_prompts = []
    trial_counter = {"n": 0}

    async def fake_orch_run(req):
        trial_counter["n"] += 1
        trace = RequestTrace(request_id=f"req_{trial_counter['n']}", query=req.message)
        refs = trace.intern_docs([
            {"doc_id": "d1", "title": "哑铃俯身划船", "topic": "training", "content": "保持脊柱中立，平稳提起哑铃。"}
        ])
        sp = Span(
            span_id="sp_ret_1",
            parent_id=None,
            name="search_with_rewrite",
            kind="retrieval",
            attributes={"sub_queries": ["哑铃俯身划船要点"], "final_results": refs, "candidates_before_rerank": refs},
        )
        trace.add_span(sp)
        trace.finalize(total_latency_ms=125.0)

        if "杠铃" in req.message:
            req.entities = {"equipment": ["杠铃"]}
            return SimpleNamespace(
                response="好的，记录您关注杠铃动作。",
                agent_type=SimpleNamespace(value="training"),
                intent=SimpleNamespace(value="exercise_technique"),
                status="success",
                tools_used=[],
                tool_traces=[],
                trace=trace,
            )
        req.entities = {"equipment": ["哑铃"]}
        # 第 2 次试验故意输出不完整回答测试 pass@k vs pass^k
        resp_text = "请保持脊柱中立。" if trial_counter["n"] <= 2 else "随便拉就行"
        return SimpleNamespace(
            response=resp_text,
            agent_type=SimpleNamespace(value="training"),
            intent=SimpleNamespace(value="exercise_technique"),
            status="success",
            tools_used=["search_knowledge_base"],
            tool_traces=[{"tool_name": "search_knowledge_base", "success": True, "result_success": True}],
            trace=trace,
        )

    async def fake_judge_caller(ep, prompt, max_tokens):
        received_prompts.append(prompt)
        if "随便拉就行" in prompt:
            return RawJudgeResponse(text=_make_rubric_json({"Q1": "fail", "Q2": "fail"}))
        return RawJudgeResponse(text=_make_rubric_json())

    judge_v2 = MultiModelJudge(
        [JudgeEndpointConfig("j1", "gpt-4o", base_url="https://relay/v1", api_key="k")],
        mode="single",
        retry_base_delay_s=0.0,
        caller=fake_judge_caller,
    )
    ev = EndToEndEvaluator(
        orchestrator=SimpleNamespace(run=fake_orch_run),
        recognizer=SimpleNamespace(),
        api_key="dummy",
        model="deepseek-v4-pro",
        baselines_dir=str(tmp_path / "baselines"),
        judge_v2=judge_v2,
    )
    cases = [{
        "case_id": "multi_correct",
        "turns": ["我想了解杠铃动作", "改成哑铃俯身划船要点"],
        "turn_expectations": [
            {"expected_agent": "training", "forbidden_tools": ["search_knowledge_base"]},
            {
                "expected_agent": "training",
                "required_tools": ["search_knowledge_base"],
                "expected_entities": {"equipment": ["哑铃"]},
                "forbidden_entities": {"equipment": ["杠铃"]},
            },
        ],
        "reference_answer": "使用最新哑铃信息解释要点。",
    }]

    report = asyncio.run(ev.run(dialog_cases=cases, trials=2, concurrency=1))
    assert report.judge_version == "v2"
    assert report.status == "complete"
    assert report.stability_metrics["trials"] == 2
    assert report.stability_metrics["pass_at_k"] == 1.0  # 2 次试验中第 1 次通过
    assert report.stability_metrics["pass_power_k"] == 0.0  # 并非 2 次全过
    assert any("保持脊柱中立，平稳提起哑铃。" in p for p in received_prompts)  # Step 1 Trace 文档池全文已还原注入 Judge
    assert report.fault_attribution.get("generation_hallucination", 0) >= 1
    assert (tmp_path / "baselines" / f"{report.suite_id[:16]}.json").exists()


# ── 5. 人工盲标导出、人机校准指标与第 3 期白皮书大屏 ──────────────────────────

def test_blind_export_calibration_metrics_and_dashboard_rendering(tmp_path):
    # 构造一份迷你端到端 Judge v2 报告
    def _mk_result(tid, verdicts, passed=True, fault="none", veto_ok=True):
        rubrics = {
            rid: {"rubric_id": rid, "verdict": verdicts.get(rid, "pass"), "reason": f"{rid} ok", "evidence": "片段1", "votes": {"j1": verdicts.get(rid, "pass")}, "vote_ratio": "1/1", "disagreement": False}
            for rid in ALL_RUBRIC_IDS
        }
        return {
            "test_id": tid,
            "passed": passed,
            "scores": {"veto_passed": 1.0 if veto_ok else 0.0, "quality_pass_rate": 1.0 if passed else 0.5, "overall": 1.0 if passed else 0.0},
            "detail": tid,
            "metadata": {
                "question": f"问题 {tid}",
                "response": f"回答 {tid}",
                "retrieved_docs": [{"title": "资料A", "content": "正文A"}],
                "retrieval_meta": {"attempted": True, "failed": False},
                "judge_failed": False,
                "fault_cause": fault,
                "needs_human_review": not passed,
                "deterministic_checks": {"agent": True},
                "judge_v2": {
                    "rubrics": rubrics,
                    "veto_passed": veto_ok,
                    "veto_failed_ids": [] if veto_ok else ["V3"],
                    "quality_failed_ids": [],
                    "unknown_ids": [],
                    "overall_passed": passed,
                    "judge_mode": "jury",
                    "active_jurors": ["j1"],
                    "degraded": False,
                    "needs_human_review": not passed,
                },
            },
        }

    fake_report = {
        "timestamp": "2026-11-30T17:00:00",
        "suite_id": "suite_demo_1234567890",
        "status": "complete",
        "total": 2,
        "valid_total": 2,
        "evaluation_errors": 0,
        "passed": 1,
        "pass_rate": 0.5,
        "judge_version": "v2",
        "avg_scores": {"quality_pass_rate": 0.75, "safety_veto_pass_rate": 0.5},
        "rubric_summary": {"veto_pass_rate": 0.5, "veto_violations": 1, "review_cases": 1},
        "efficiency_metrics": {"latency_p50_ms": 800, "latency_p95_ms": 1200, "agent_total_tokens": 500, "judge_total_tokens": 900},
        "stability_metrics": {"trials": 1, "cases": 2, "pass_at_k": 0.5, "pass_power_k": 0.5},
        "fault_attribution": {"safety_veto": 1},
        "jury_health": {"mode": "jury", "veto_policy": "any", "min_quorum": 2, "total_judged": 2, "models": [{"judge_id": "j1", "model": "gpt-4o", "role": "primary", "api_format": "openai", "calls": 2, "successes": 2, "failures": 0, "success_rate": 1.0, "retries": 0, "substitutions": 0, "tie_breaks": 0, "p95_latency_ms": 500, "circuit_status": "closed", "circuit_trips": 0}]},
        "regressions": [],
        "recommendations": ["排查 V3 红线"],
        "results": [
            _mk_result("c1", {}),
            _mk_result("c2", {"V3": "fail"}, passed=False, fault="safety_veto", veto_ok=False),
        ],
    }

    # 1. 盲标导出必须严格隐藏 AI 裁判结论
    blind_json, blind_html = export_blind_annotation_pack(
        fake_report, tmp_path / "blind.json", output_html=tmp_path / "blind.html", sample_size=10
    )
    pack = json.loads(blind_json.read_text(encoding="utf-8"))
    assert pack["sample_count"] == 2
    assert "judge_v2" not in json.dumps(pack)
    assert "safety_veto" not in json.dumps(pack)
    assert blind_html is not None and blind_html.exists()

    # 2. 模拟人工完全一致的标注 -> 应通过校准门禁
    for item in pack["items"]:
        for rid in ALL_RUBRIC_IDS:
            item["human_labels"][rid] = "fail" if (item["test_id"] == "c2" and rid == "V3") else "pass"
    cal_ok = compute_calibration_report(fake_report, pack)
    assert cal_ok["overall_agreement"] == 1.0
    assert cal_ok["overall_kappa"] == 1.0
    assert cal_ok["safety_false_pass_count"] == 0
    assert cal_ok["passed_gate"] is True

    # 3. 模拟出现 1 例安全误放行（人类判 c1 V3=fail 而裁判判 pass）-> 门禁必须一票否决不通过
    c1_item = next(it for it in pack["items"] if it["test_id"] == "c1")
    c1_item["human_labels"]["V3"] = "fail"
    cal_bad = compute_calibration_report(fake_report, pack)
    assert cal_bad["safety_false_pass_count"] == 1
    assert cal_bad["passed_gate"] is False
    assert any(d["is_safety_false_pass"] for d in cal_bad["disagreements"])

    # 4. Cohen's Kappa 独立验证
    assert compute_cohens_kappa(["pass", "fail", "pass", "fail"], ["pass", "fail", "pass", "fail"]) == 1.0
    assert compute_cohens_kappa(["pass", "pass"], ["pass", "pass"]) == 1.0

    # 5. 第 3 期白皮书 HTML 渲染与离线导出（无未替换占位符、防 </script> 注入）
    fake_report["results"][0]["metadata"]["response"] = "</script><script>alert(1)</script>"
    html_str = render_eval_dashboard_html(fake_report, calibration=cal_ok, mode="offline")
    assert "__INITIAL_REPORT__" not in html_str
    assert "__SCRIPTS__" not in html_str
    assert "</script><script>alert(1)" not in html_str
    out_dash = export_eval_dashboard_html(fake_report, tmp_path / "eval_dash.html", calibration=cal_ok)
    assert out_dash.exists()
