"""
白皮书风格 Step 4 Before vs After 多策略消融对比可视化界面（第 4 期）。

设计说明：
  - 前端 HTML / CSS / JS 独立维护在 `evaluation/templates/ablation_dashboard.*`；
  - 零外部 CDN，纯原生 SVG 绘制多策略分组柱状图与延迟-精度权衡散点图，单文件双击即开；
  - 双模式运行：在线挂在 FastAPI `GET /dashboard/ablation` + 离线一键导出静态 `.html`。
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
    r"__(TITLE|SUBTITLE|STYLES|INITIAL_REPORT|ABLATION_META|SCRIPTS)__"
)


@lru_cache(maxsize=1)
def _load_ablation_template_assets() -> Tuple[str, str, str]:
    html_tpl = (_TEMPLATES_DIR / "ablation_dashboard.html").read_text(encoding="utf-8")
    css_text = (_TEMPLATES_DIR / "ablation_dashboard.css").read_text(encoding="utf-8")
    js_text = (_TEMPLATES_DIR / "ablation_dashboard.js").read_text(encoding="utf-8")
    return html_tpl, css_text, js_text


def _safe_json_for_script(payload: Any) -> str:
    return (
        json.dumps(payload, ensure_ascii=False)
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_ablation_dashboard_html(
    report: Optional[Dict[str, Any]],
    *,
    title: str = "EchoMind · Step 4 RAG 优化 Before vs After 实验对比白皮书",
    subtitle: str = "Embedding 重构 (BGE-M3) × 分片改造 (A/B/C/D) × 三视角异构改写 × BGE-Reranker 落地闭环",
    mode: str = "offline",
    api_endpoint: str = "/eval/ablation/latest",
) -> str:
    """渲染自包含白皮书风格 Step 4 Before vs After 实验对比 HTML 页面。"""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    html_tpl, css_text, js_text = _load_ablation_template_assets()
    replacements = {
        "__TITLE__": html_lib.escape(title),
        "__SUBTITLE__": html_lib.escape(subtitle),
        "__STYLES__": css_text,
        "__INITIAL_REPORT__": _safe_json_for_script(report),
        "__ABLATION_META__": _safe_json_for_script(
            {
                "mode": mode,
                "api_endpoint": api_endpoint,
                "generated_at": generated_at,
            }
        ),
        "__SCRIPTS__": js_text,
    }
    return _PLACEHOLDER_RE.sub(lambda m: replacements[m.group(0)], html_tpl)


def export_ablation_dashboard_html(
    report: Dict[str, Any],
    output_path: str | pathlib.Path,
    *,
    title: str = "EchoMind · Step 4 RAG 优化 Before vs After 实验对比白皮书",
    subtitle: str = "Embedding 重构 × 分片改造 × 三视角异构改写 × 重排落地闭环（离线单文件报告）",
) -> pathlib.Path:
    """将 Step 4 消融报告导出为可双击打开的单文件静态 HTML。"""
    target = pathlib.Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    html = render_ablation_dashboard_html(report, title=title, subtitle=subtitle, mode="offline")
    target.write_text(html, encoding="utf-8")
    return target
