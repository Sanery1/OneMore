"""Aggregate repeat measurements without mixing evaluation denominators."""

from __future__ import annotations

import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from bench.metrics import saved_case_ids
from bench.rewrite_experiments import CONTRASTS, HITS, LONG, ROUTES, SHORT, _write_json

NEGATIVE = "negative_rejected"
METRIC_NAMES = dict(zip((*HITS, NEGATIVE), ("Hit@1", "Hit@3", "Hit@5", "负样本拒绝"), strict=True))
QUERY_TYPES = ("concept", "colloquial", "en_abbrev", "multi_doc")


def _distribution(counts: list[int], total: int) -> dict:
    low, high = min(counts), max(counts)
    middle = statistics.median(counts)
    radius = max(middle - low, high - middle)
    return {
        "denominator": total, "counts": counts, "mean_count": statistics.mean(counts),
        "min_count": low, "max_count": high, "spread_cases": high - low, "radius_cases": radius,
        "mean": statistics.mean(counts) / total, "min": low / total, "max": high / total,
        "radius": radius / total,
    }


def _metrics(runs: list, groups: tuple, keys: tuple) -> dict:
    return {
        group: {
            key: _distribution(
                [sum(int(row["groups"][group]["metrics"][key]) for row in rows) for rows in runs], len(runs[0])
            )
            for key in keys
        }
        for group in groups
    }


def _contrast(groups: dict, a: str, b: str, reference: dict) -> dict:
    out = {}
    for key in HITS:
        left, right = groups[a][key], groups[b][key]
        total = left["denominator"]
        counts = [x - y for x, y in zip(left["counts"], right["counts"], strict=True)]
        delta = _distribution(counts, total)
        floor_cases = max(left["radius_cases"], right["radius_cases"], reference.get(key, 0))
        magnitude = abs(delta["mean_count"])
        verdict = "等于" if magnitude == floor_cases else "大于" if magnitude > floor_cases else "小于"
        out[key] = {
            **delta, "noise_floor": floor_cases / total, "noise_floor_cases": floor_cases,
            "versus_noise_floor": verdict,
        }
    return out


def _noise_breakdown(runs: list, groups: tuple) -> dict:
    by_group = {}
    for group in groups:
        unstable_pools = 0
        unstable_queries = 0
        flips = {key: 0 for key in HITS}
        fixed_input_flips = {key: 0 for key in HITS}
        for case_runs in zip(*runs, strict=True):
            samples = [row["groups"][group] for row in case_runs]
            pools = {tuple((doc["title"], doc["text_sha256"]) for doc in sample["pool"]) for sample in samples}
            queries = {sample["rank_query"] for sample in samples}
            unstable_pools += len(pools) > 1
            unstable_queries += len(queries) > 1
            for key in HITS:
                if len({sample["metrics"][key] for sample in samples}) > 1:
                    flips[key] += 1
                    fixed_input_flips[key] += len(pools) == len(queries) == 1
        by_group[group] = {
            "positive_cases_with_pool_changes": unstable_pools,
            "positive_cases_with_rank_query_changes": unstable_queries,
            "positive_cases_with_hit_flips": flips,
            "positive_cases_with_fixed_input_hit_flips": fixed_input_flips,
        }
    return by_group


def _table(title: str, scopes: dict[str, dict]) -> list[str]:
    rows = [
        f"## {title}", "",
        "| 范围 | 组 | 指标 | 分母 | 逐次命中数 | Mean | [Min, Max] | 极差 / 噪声半径（例） |",
        "|---|---|---|---:|---|---:|---|---|",
    ]
    for scope, groups in scopes.items():
        for group, metrics in groups.items():
            for key, stat in metrics.items():
                counts = ", ".join(str(x) for x in stat["counts"])
                rows.append(
                    f"| {scope} | {group} | {METRIC_NAMES[key]} | {stat['denominator']} | {counts} | "
                    f"{stat['mean']:.2%} | [{stat['min']:.2%}, {stat['max']:.2%}] | "
                    f"{stat['spread_cases']} / {stat['radius_cases']:g} |"
                )
    return [*rows, ""]


def _contrast_lines(scopes: dict) -> list[str]:
    rows = ["## 配对比较", ""]
    for scope, contrasts in scopes.items():
        rows.extend([f"### {scope}", ""])
        for pair, stats in contrasts.items():
            left, right = pair.split(" vs ")
            for key, stat in stats.items():
                # Orient declines as a gain for the other group while preserving the paired range.
                a, b, low, high, mean = left, right, stat["min"], stat["max"], stat["mean"]
                if mean < 0:
                    a, b, low, high, mean = b, a, -high, -low, -mean
                rows.append(
                    f"- {METRIC_NAMES[key]}，{a} 组比 {b} 组高 {mean * 100:.2f} 个百分点"
                    f"（{len(stat['counts'])} 次运行区间 [{low * 100:+.2f}, {high * 100:+.2f}]，"
                    f"噪声底为 ±{stat['noise_floor'] * 100:.2f} 个百分点），差异{stat['versus_noise_floor']}噪声底。"
                )
        rows.append("")
    return rows


def _query_type_extremes(contrasts: dict) -> list[str]:
    rows = [
        "## 各对照差异最大的题型", "",
        "| 对照 | 指标 | 题型 | 平均差值（百分点） | 超过噪声底且五轮均为正的题型 |",
        "|---|---|---|---:|---|",
    ]
    for a, b in CONTRASTS:
        pair = f"{a} vs {b}"
        for key in HITS:
            stats = {label: contrasts[label][pair][key] for label in QUERY_TYPES}
            magnitude = max(abs(stat["mean"]) for stat in stats.values())
            leaders = [label for label, stat in stats.items() if abs(stat["mean"]) == magnitude]
            deltas = ", ".join(f"{stats[label]['mean'] * 100:+.2f}" for label in leaders)
            positive = [
                label for label, stat in stats.items()
                if stat["min_count"] > 0 and stat["versus_noise_floor"] == "大于"
            ]
            rows.append(f"| {pair} | {METRIC_NAMES[key]} | {', '.join(leaders)} | {deltas} | {', '.join(positive) or '无'} |")
    return [*rows, ""]


def write_report(out: Path, metadata: dict, data: dict) -> None:
    noise = metadata["kind"] == "noise"
    summary = {**metadata, "completed_at": datetime.now(timezone.utc).isoformat(), "datasets": {}}
    markdown = [
        "# 重复运行噪声" if noise else "# 改写拆解",
        "", f"`{metadata['command']}`", "",
        "复现需要本地 `data/chroma_ablation/` 的 BGE-M3 父子索引和已配置的在线 Embedding / 改写 / 千帆服务。"
        "长文档与短卡片各用自己的索引。检索采用对现有向量的精确 cosine 扫描。",
        "极差为最大命中数减最小命中数。噪声半径取与中位数的最大偏离，比较时采用两组中较大的半径。",
        "区间使用每轮同题配对的百分点差值。均值与噪声持平时写作等于。",
        "",
    ]
    all_metrics = {}
    type_metrics = {}
    negative_metrics = {}
    contrasts = {}
    external_noise = {}
    noise_path = out.parent / "noise-phase1" / "summary.json"
    if not noise and noise_path.exists():
        independent = json.loads(noise_path.read_text(encoding="utf-8"))
        reference_fields = (
            "embedding_model", "reranker_model", "reranker_instruction",
            "reranker_max_doc_chars", "rewrite_model", "frozen_manifest_sha256",
        )
        if independent["repeat"] >= 5 and all(independent[key] == metadata[key] for key in reference_fields):
            external_noise = independent["datasets"][LONG]["noise_floor_cases"]
            summary["longdoc_noise_reference"] = noise_path.parent.name
    if not noise:
        markdown.extend([
            "候选池和重排 query 的控制分别是 G2−G1、G3−G2、G4−G1。"
            "G2 使用原句和术语各取前五，同一父块只计一次，缺额从原句 Top-10 补齐。"
            "G3 每路取前五，按 cosine 降序合并去重，缺额从原句 Top-10 补齐。"
            "G3−G2 衡量四路按分数合池相对于原句加术语配额的整体效应。",
            "短卡片的 general 主题只有 4 个候选。主题内候选不足时，以无主题过滤的相似度排名补齐。"
            "短卡片和各题型用各自的重复测量估计噪声。"
            + ("长文档额外取独立噪声实验测得的上限。" if external_noise else ""),
            "负样本拒绝沿用 0.35 阈值。长文档追加 12 条负样本后，与原始 3 条分别统计。",
            "",
        ])
    for name, dataset in data.items():
        runs = dataset["runs"]
        groups = tuple(runs[0][0]["groups"])
        positives = [[row for row in rows if not row["is_negative"]] for rows in runs]
        negative = [[row for row in rows if row["is_negative"]] for rows in runs]
        extension_ids = set(dataset["extra_ids"])
        base_negative = [[row for row in rows if row["case_id"] not in extension_ids] for rows in negative]
        by_group = _metrics(positives, groups, HITS)
        negatives = _metrics(base_negative, groups, (NEGATIVE,))
        all_metrics[name] = by_group
        negative_metrics[name] = negatives
        result = {
            "groups": by_group,
            "negative": negatives,
            "pool_sizes": {
                group: [
                    {
                        "min": min(len(row["groups"][group]["pool"]) for row in rows),
                        "max": max(len(row["groups"][group]["pool"]) for row in rows),
                    }
                    for rows in runs
                ]
                for group in groups
            },
        }
        summary["datasets"][name] = result
        if extension_ids:
            all_negative = _metrics(negative, groups, (NEGATIVE,))
            result["negative_extended"] = all_negative
            negative_metrics[f"{name}_neg_ext"] = all_negative
        if noise:
            result["noise_floor_cases"] = {
                key: max(by_group[group][key]["radius_cases"] for group in groups) for key in HITS
            }
            result["variation_breakdown"] = _noise_breakdown(positives, groups)
            continue
        scopes = {name: by_group}
        if name == SHORT:
            for label in QUERY_TYPES:
                subset = [[row for row in rows if row["query_type"] == label] for rows in positives]
                type_metrics[label] = _metrics(subset, groups, HITS)
            result["query_type"] = type_metrics
            scopes.update(type_metrics)
        for scope, metrics in scopes.items():
            contrasts[scope] = {
                f"{a} vs {b}": _contrast(metrics, a, b, external_noise if scope == LONG else {})
                for a, b in CONTRASTS
            }
        result["saved_cases"] = {
            f"{a} vs {b}": [
                saved_case_ids(
                    [{**row, "metrics": row["groups"][b]["metrics"]} for row in rows],
                    [{**row, "metrics": row["groups"][a]["metrics"]} for row in rows],
                )
                for rows in positives
            ]
            for a, b in CONTRASTS
        }
        result["g3_candidate_sources"] = {
            route: [
                sum(
                    len({d["id"] for d in row["groups"]["G3"]["pool"]} & {d["id"] for d in row["routes"][route]})
                    for row in rows
                )
                for rows in runs
            ]
            for route in ROUTES
        }
    markdown.extend(_table("正样本", all_metrics))
    markdown.extend(_table("负样本", negative_metrics))
    if noise:
        probe = json.loads((out / "fixed_input_probe.json").read_text(encoding="utf-8"))
        rank_orders = [row["rank_order"] for row in probe["responses"]]
        changed_positions = [
            rank for rank, candidates in enumerate(zip(*rank_orders, strict=True), start=1)
            if len(set(candidates)) > 1
        ]
        summary["fixed_input_probe"] = {
            key: probe[key] for key in ("case_id", "same_scores", "same_order", "same_api_order", "score_ranges")
        }
        summary["fixed_input_probe"]["changed_rank_positions"] = changed_positions
        change = "相同" if probe["same_scores"] else "有变化"
        order = "相同" if probe["same_order"] else "有变化"
        spread = max(row["spread"] for row in probe["score_ranges"].values())
        markdown.extend([
            "## 固定输入重排", "",
            "裸召回请求 Top-10，父块去重后实得数量记录在 `summary.json` 的 `pool_sizes`。"
            "线上改写组每路召回五条，按原句、术语、HyDE、抽象的顺序合并去重。", "",
            f"`{probe['case_id']}` 的同一 query 与同一批 {len(probe['pool'])} 个候选连续请求 10 次，"
            f"原始分数{change}，排序{order}，最大分差 {spread:.10g}。",
            "出现变化的排序位置为 " + ("、".join(map(str, changed_positions)) or "无") + "。"
            "只有候选和 query 都相同的命中翻转才计入固定输入列。", "",
            "千帆重排 API 的公开请求参数未提供 temperature 或 seed。"
            " [固定输入请求体哈希及原始分数](fixed_input_probe.json)"
            " · [千帆重排序 API](https://cloud.baidu.com/doc/qianfan-api/s/Umwbqlwwc)", "",
            "| 策略 | 候选池变化题数 | 重排 query 变化题数 | 命中翻转题数 @1/@3/@5 | 固定输入的翻转题数 @1/@3/@5 |",
            "|---|---:|---:|---|---|",
        ])
        for group, stat in summary["datasets"][LONG]["variation_breakdown"].items():
            flips = "/".join(str(stat["positive_cases_with_hit_flips"][key]) for key in HITS)
            fixed = "/".join(str(stat["positive_cases_with_fixed_input_hit_flips"][key]) for key in HITS)
            markdown.append(
                f"| {group} | {stat['positive_cases_with_pool_changes']} | "
                f"{stat['positive_cases_with_rank_query_changes']} | {flips} | {fixed} |"
            )
        markdown.append("")
    else:
        markdown.extend(_table("短卡片按 query_type 分组", type_metrics))
        markdown.extend(_query_type_extremes(contrasts))
        markdown.extend(["`multi_doc` 共 6 题，每题对应 16.67 个百分点。", ""])
        markdown.extend(_contrast_lines(contrasts))
        summary["contrasts"] = contrasts
    _write_json(out / "summary.json", summary)
    (out / "report.md").write_text("\n".join(markdown), encoding="utf-8")
