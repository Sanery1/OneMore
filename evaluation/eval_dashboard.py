"""
白皮书风格端到端 Judge v2 与人机校准可视化大屏（Step 3 第 3 期）

设计说明：
  - 前端 HTML / CSS / JS 独立维护在 `evaluation/templates/eval_dashboard.*`；
  - 零外部 CDN，纯原生 SVG 绘制故障归因环形图与人机一致率进度条（带 85% 达标虚线），单文件 HTML 双击离线即开；
  - 核心模块：
      1. 美团白皮书四层 KPI 总览卡（结果层 / 过程层 / 效率层 / 安全零容忍红绿灯 + 基线涨跌 + pass@k/pass^k）
      2. 陪审团健康度与 4 层容灾降级状态条（各模型成功率、延迟、熔断与顶替统计）
      3. Rubric 二元热力矩阵（V3~V5 红线 + Q1~Q6 质量/忠实度，点击下钻查看真实检索片段与各评委投票引证）
      4. 故障自动归因环形图与分类统计
      5. 人机盲标校准对齐图（总体一致率、Cohen's Kappa、安全误放行率与逐条分歧明细）
  - 双模式运行：在线挂在 FastAPI `GET /dashboard/eval` + 离线一键导出静态 `.html`。
"""
from __future__ import annotations

import html as html_lib
import json
import pathlib
import re
from datetime import datetime
from functools import lru_cache
from typing import Any, Dict, Optional, Tuple

_TEMPLATES_DIR = pathlib.Path(__file__).resolve().parent / "templates"
_PLACEHOLDER_RE = re.compile(
    r"__(TITLE|SUBTITLE|STYLES|INITIAL_REPORT|INITIAL_CALIBRATION|EVAL_DASH_META|SCRIPTS)__"
)


@lru_cache(maxsize=1)
def _load_eval_template_assets() -> Tuple[str, str, str]:
    html_tpl = (_TEMPLATES_DIR / "eval_dashboard.html").read_text(encoding="utf-8")
    css_text = (_TEMPLATES_DIR / "eval_dashboard.css").read_text(encoding="utf-8")
    js_text = (_TEMPLATES_DIR / "eval_dashboard.js").read_text(encoding="utf-8")
    return html_tpl, css_text, js_text


def _safe_json_for_script(payload: Any) -> str:
    return (
        json.dumps(payload, ensure_ascii=False)
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _normalize_report(report: Any) -> Optional[Dict[str, Any]]:
    if report is None:
        return None
    if isinstance(report, dict):
        return report
    if hasattr(report, "to_dict") and callable(report.to_dict):
        return report.to_dict()
    return None


def render_eval_dashboard_html(
    report: Any,
    *,
    calibration: Optional[Dict[str, Any]] = None,
    title: str = "EchoMind · 端到端 Judge v2 与人机校准白皮书大屏",
    subtitle: str = "Step 3 · 四层评测仪表盘 · 多模型陪审团容灾 · V3~V5/Q1~Q6 热力矩阵 · 人机盲标对齐",
    mode: str = "offline",
    api_endpoint: str = "/eval/e2e/latest",
) -> str:
    """渲染自包含白皮书风格端到端评测与人机校准交互式 HTML 页面。"""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    html_tpl, css_text, js_text = _load_eval_template_assets()
    report_dict = _normalize_report(report)
    replacements = {
        "__TITLE__": html_lib.escape(title),
        "__SUBTITLE__": html_lib.escape(subtitle),
        "__STYLES__": css_text,
        "__INITIAL_REPORT__": _safe_json_for_script(report_dict),
        "__INITIAL_CALIBRATION__": _safe_json_for_script(calibration),
        "__EVAL_DASH_META__": _safe_json_for_script(
            {
                "mode": mode,
                "api_endpoint": api_endpoint,
                "generated_at": generated_at,
            }
        ),
        "__SCRIPTS__": js_text,
    }
    return _PLACEHOLDER_RE.sub(lambda m: replacements[m.group(0)], html_tpl)


def export_eval_dashboard_html(
    report: Any,
    output_path: str | pathlib.Path,
    *,
    calibration: Optional[Dict[str, Any]] = None,
    title: str = "EchoMind · 端到端 Judge v2 与人机校准白皮书大屏",
    subtitle: str = "Step 3 · 四层评测 · 多模型陪审团容灾 · Rubric 热力矩阵与人机校准（离线单文件报告）",
) -> pathlib.Path:
    """将端到端评测报告（及可选校准报告）导出为可双击打开的单文件静态 HTML。"""
    target = pathlib.Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    html = render_eval_dashboard_html(
        report,
        calibration=calibration,
        title=title,
        subtitle=subtitle,
        mode="offline",
    )
    target.write_text(html, encoding="utf-8")
    return target
