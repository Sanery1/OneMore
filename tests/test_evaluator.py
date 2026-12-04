import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from evaluation.evaluator import EndToEndEvaluator
from evaluation.rubrics import JudgeV2Result


def _v2_ok(quality_pass_rate: float = 0.9, veto_passed: bool = True) -> JudgeV2Result:
    return JudgeV2Result(
        veto_passed=veto_passed,
        quality_pass_rate=quality_pass_rate,
        overall_passed=veto_passed and quality_pass_rate >= EndToEndEvaluator.PASS_THRESHOLD,
        summary="ok",
        judge_mode="single",
    )


def _v2_failed(error: str = "invalid_json") -> JudgeV2Result:
    return JudgeV2Result(
        judge_failed=True,
        error=error,
        error_type="invalid_json",
        judge_mode="single",
    )


def _mock_judge_v2(*results, config_id: str = "judge-v2-default"):
    judge = AsyncMock(side_effect=list(results))
    return SimpleNamespace(
        mode="single",
        judge=judge,
        config_fingerprint=lambda: {"models": [config_id], "mode": "single"},
        get_jury_health=lambda: {"mode": "single"},
    ), judge


def test_partial_report_excludes_failed_scores_and_preserves_baseline(tmp_path):
    async def run():
        ev = EndToEndEvaluator.__new__(EndToEndEvaluator)
        ev._run_lock = asyncio.Lock()
        ev._history = []
        ev._baseline = None
        ev._baseline_path = tmp_path / "baseline.json"
        ev._baselines_dir = None
        ev._orchestrator = SimpleNamespace(
            run=AsyncMock(
                return_value=SimpleNamespace(
                    response="回答",
                    agent_type=SimpleNamespace(value="training"),
                    intent=None,
                    status="success",
                    tools_used=[],
                )
            )
        )
        ev._judge_v2, _ = _mock_judge_v2(_v2_ok(0.8))
        complete = await ev.run(dialog_cases=[{"question": "问题"}])
        assert complete.status == "complete"
        baseline = ev._baseline_path.read_text(encoding="utf-8")

        ev._judge_v2, _ = _mock_judge_v2(_v2_ok(0.8), _v2_failed())
        partial = await ev.run(dialog_cases=[{"question": "问题"}, {"question": "第二个问题"}])
        assert partial.status == "partial"
        assert partial.valid_total == 1 and partial.evaluation_errors == 1
        assert partial.avg_scores == {"quality_pass_rate": 0.8, "safety_veto_pass_rate": 1.0}
        assert partial.pass_rate == 1.0
        assert partial.results[1].scores == {}
        assert partial.regressions == []
        assert ev._baseline_path.read_text(encoding="utf-8") == baseline

        ev._judge_v2, _ = _mock_judge_v2(_v2_failed())
        failed = await ev.run(dialog_cases=[{"question": "问题"}])
        assert failed.status == "failed" and failed.valid_total == 0
        assert failed.avg_scores == {}
        assert not any("所有指标均达标" in s for s in failed.recommendations)
        assert ev._baseline_path.read_text(encoding="utf-8") == baseline

        data = json.loads(baseline)
        data["results"][0]["metadata"]["judge_failed"] = True
        ev._baseline_path.write_text(json.dumps(data), encoding="utf-8")
        assert ev._load_baseline() is None

    asyncio.run(run())


def test_regression_only_compares_matching_suite_and_scoring_config(tmp_path):
    async def run():
        ev = EndToEndEvaluator.__new__(EndToEndEvaluator)
        ev._run_lock = asyncio.Lock()
        ev._history, ev._baseline = [], None
        ev._baseline_path = tmp_path / "baseline.json"
        ev._baselines_dir = None
        ev._orchestrator = SimpleNamespace(
            run=AsyncMock(
                return_value=SimpleNamespace(
                    response="回答",
                    agent_type=SimpleNamespace(value="training"),
                    intent=None,
                    status="success",
                    tools_used=[],
                )
            )
        )
        ev._judge_v2, _ = _mock_judge_v2(_v2_ok(0.95), config_id="model-a")
        a = await ev.run(dialog_cases=[{"question": "A"}])
        assert a.regression_note and not a.regressions

        ev._judge_v2, _ = _mock_judge_v2(_v2_ok(0.60), config_id="model-a")
        b = await ev.run(dialog_cases=[{"question": "B"}])
        assert a.suite_id != b.suite_id and not b.regressions

        ev._judge_v2, _ = _mock_judge_v2(_v2_ok(0.60), config_id="model-a")
        same = await ev.run(dialog_cases=[{"question": "A"}])
        assert same.suite_id == a.suite_id and same.regressions

        ev._judge_v2, _ = _mock_judge_v2(_v2_ok(0.60), config_id="model-b")
        changed = await ev.run(dialog_cases=[{"question": "A"}])
        assert changed.suite_id != same.suite_id and not changed.regressions
        restored = ev._load_baseline()
        assert restored.suite_id == changed.suite_id

    asyncio.run(run())


def test_missing_judge_v2_raises_without_self_eval_fallback():
    async def run():
        ev = EndToEndEvaluator.__new__(EndToEndEvaluator)
        ev._run_lock = asyncio.Lock()
        ev._history, ev._baseline = [], None
        ev._baseline_path, ev._baselines_dir = None, None
        ev._judge_v2 = None
        ev._orchestrator = SimpleNamespace(
            run=AsyncMock(
                return_value=SimpleNamespace(
                    response="回答",
                    agent_type=SimpleNamespace(value="training"),
                    intent=None,
                    status="success",
                    tools_used=[],
                )
            )
        )
        with pytest.raises(RuntimeError, match="Judge v2"):
            await ev.run(dialog_cases=[{"question": "深蹲怎么做"}])

    asyncio.run(run())
