"""
白皮书风格交互式 Trace 瀑布流可视化界面（Step 1 第 1 期）

设计说明：
  - 前端 HTML / CSS / JS 独立维护在 `evaluation/templates/` 下，告别大段 Python f-string；
  - 渲染时由 Python 自动内联为自包含单文件 HTML（零外部 CDN、零构建工具，双击离线即开）；
  - 不注入冗余的 `span_tree` 克隆体，且前端自动从 `trace.documents` 文档池按 `doc_ref` 还原完整原文；
  - 双模式运行：
      * 在线模式：挂载在 FastAPI `GET /dashboard`，支持线上 / 评测来源切换与实时刷新
      * 离线模式：一键导出单文件 `.html`，内置精简去重后的完整 Trace 快照
"""
from __future__ import annotations

import argparse
import html as html_lib
import json
import pathlib
import re
from datetime import datetime
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Tuple, Union

from monitor.tracing import RequestTrace, TraceStore

_TEMPLATES_DIR = pathlib.Path(__file__).resolve().parent / "templates"
_PLACEHOLDER_RE = re.compile(
    r"__(TITLE|SUBTITLE|STYLES|INITIAL_TRACES|DASHBOARD_META|SCRIPTS)__"
)


@lru_cache(maxsize=1)
def _load_template_assets() -> Tuple[str, str, str]:
    html_tpl = (_TEMPLATES_DIR / "dashboard.html").read_text(encoding="utf-8")
    css_text = (_TEMPLATES_DIR / "dashboard.css").read_text(encoding="utf-8")
    js_text = (_TEMPLATES_DIR / "dashboard.js").read_text(encoding="utf-8")
    return html_tpl, css_text, js_text


def _normalize_traces(traces: Iterable[Union[RequestTrace, Dict[str, Any]]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for item in traces or []:
        if isinstance(item, RequestTrace):
            raw = item.to_dict(include_tree=False)
        elif isinstance(item, dict):
            # 去掉前端未使用的 span_tree 冗余克隆，避免内联 HTML 体积翻倍
            raw = {k: v for k, v in item.items() if k != "span_tree"}
        else:
            continue
        normalized.append(raw)
    return normalized


def _safe_json_for_script(payload: Any) -> str:
    """将 JSON 安全内联到 <script> 中，防止 </script> 提前闭合标签。"""
    return (
        json.dumps(payload, ensure_ascii=False)
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_dashboard_html(
    traces: Iterable[Union[RequestTrace, Dict[str, Any]]],
    *,
    title: str = "EchoMind · Agent 可观测性 Trace 白皮书视图",
    subtitle: str = "Step 1 · 全链路嵌套 Span 瀑布流 · 完整检索与工具快照下钻",
    mode: str = "offline",
    api_endpoint: str = "/trace/full",
    source: str = "online",
) -> str:
    """渲染自包含白皮书风格交互式 Trace 瀑布流 HTML 页面。"""
    items = _normalize_traces(traces)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    safe_title = html_lib.escape(title)
    safe_subtitle = html_lib.escape(subtitle)
    data_json = _safe_json_for_script(items)
    meta_json = _safe_json_for_script(
        {
            "mode": mode,
            "api_endpoint": api_endpoint,
            "source": source,
            "generated_at": generated_at,
            "trace_count": len(items),
        }
    )

    html_tpl, css_text, js_text = _load_template_assets()
    replacements = {
        "__TITLE__": safe_title,
        "__SUBTITLE__": safe_subtitle,
        "__STYLES__": css_text,
        "__INITIAL_TRACES__": data_json,
        "__DASHBOARD_META__": meta_json,
        "__SCRIPTS__": js_text,
    }
    return _PLACEHOLDER_RE.sub(lambda m: replacements[m.group(0)], html_tpl)


def export_dashboard_html(
    traces: Iterable[Union[RequestTrace, Dict[str, Any]]],
    output_path: Union[str, pathlib.Path],
    *,
    title: str = "EchoMind · Agent 可观测性 Trace 白皮书视图",
    subtitle: str = "Step 1 · 全链路嵌套 Span 瀑布流 · 离线单文件交互报告",
) -> pathlib.Path:
    """将 Trace 列表一键导出为可双击打开的单文件静态 HTML。"""
    target = pathlib.Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    html = render_dashboard_html(traces, title=title, subtitle=subtitle, mode="offline")
    target.write_text(html, encoding="utf-8")
    return target


def export_from_jsonl(
    jsonl_path: Union[str, pathlib.Path],
    output_path: Union[str, pathlib.Path],
    *,
    limit: int = 50,
    title: str = "EchoMind · Agent 可观测性 Trace 白皮书视图",
) -> pathlib.Path:
    """从 JSONL Trace 文件一键导出离线单文件交互 HTML 报告。"""
    records = list(reversed(TraceStore.load_from_jsonl(jsonl_path, limit=limit)))
    return export_dashboard_html(records, output_path, title=title)


def _main() -> None:
    parser = argparse.ArgumentParser(description="导出 EchoMind 白皮书风 Trace 瀑布流静态 HTML")
    parser.add_argument("--input", "-i", default="data/traces/traces.jsonl", help="输入 JSONL 路径")
    parser.add_argument("--output", "-o", default="data/traces/dashboard.html", help="输出 HTML 路径")
    parser.add_argument("--limit", "-n", type=int, default=50, help="最多加载最近 N 条 Trace")
    args = parser.parse_args()
    out = export_from_jsonl(args.input, args.output, limit=args.limit)
    print(f"已生成离线 Trace 瀑布流可视化页面: {out.resolve()}")


if __name__ == "__main__":
    _main()
