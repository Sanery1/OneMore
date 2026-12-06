"""Re-score reviewed /chat evidence or capture a new batch for source review."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from statistics import mean
import uuid
from pathlib import Path

import httpx

from bench.cli import ROOT, verify_frozen_manifest
from core.citations import ABSTAIN_TEXT, REFERENCE

SUITE = ROOT / "data/eval/suites/citation_v1.json"
RESULTS = ROOT / "bench/results/citation-v1"
UNCERTAIN = "uncertain"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def review_hash(response: dict) -> str:
    evidence = [response["response"], response["sources"]]
    return hashlib.sha256(json.dumps(evidence, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


async def capture_suite(
    client: httpx.AsyncClient, suite: dict, *, trace_store=None, fetch_trace: bool = False,
) -> dict:
    run_id = uuid.uuid4().hex

    async def capture_case(case: dict) -> dict:
        case_id = case["case_id"]
        turn_id = f"citation-{run_id}-{case_id}"
        resp = await client.post("/chat", json={
            "message": case["query"], "user_id": "citation-eval",
            "conv_id": turn_id, "client_request_id": turn_id,
        })
        if resp.status_code < 500:
            resp.raise_for_status()
        response = resp.json()
        result = {"case_id": case_id, "http_status": resp.status_code, "response": response}
        trace = None
        request_id = response.get("request_id")
        if request_id and trace_store is not None:
            trace = trace_store(request_id)
        elif request_id and fetch_trace:
            trace_response = await client.get("/trace/full", params={"request_id": request_id})
            if trace_response.is_success:
                trace = trace_response.json().get("trace") or {}
            else:
                result["trace_http_status"] = trace_response.status_code
        if trace is not None:
            spans = []
            for span in trace.get("spans", []):
                kind = span["kind"]
                if kind in {"citation_validation", "evidence_gate"}:
                    spans.append(span)
                elif kind == "llm_call" or (kind == "composer" and span["attributes"].get("llm_called")):
                    spans.append({
                        "name": span["name"],
                        "kind": kind,
                        "stop_reason": span["attributes"].get("stop_reason"),
                        "output_tokens": span.get("output_tokens"),
                    })
            result["trace"] = spans
        return result

    rows = []
    for case in suite["cases"]:
        rows.append(await capture_case(case))
    return {"cases": rows}


def score(suite: dict, captured: dict, annotations: dict) -> dict:
    cases = {case["case_id"]: case for case in suite["cases"]}
    rows = {row["case_id"]: row["response"] for row in captured["cases"]}
    if rows.keys() != cases.keys() or len(rows) != len(captured["cases"]):
        raise ValueError("Captured responses must match the frozen case set exactly")
    reviews = annotations["cases"]
    if reviews.keys() != cases.keys():
        raise ValueError("Citation reviews must match the frozen case set exactly")

    correct_citations = total_citations = correct_refusals = negative = false_refusals = positive = 0
    uncertain_citations = 0
    outcomes = {}
    for case_id, case in cases.items():
        response, review = rows[case_id], reviews[case_id]
        if review_hash(response) != review["response_sha256"]:
            raise ValueError(f"{case_id}: response or evidence changed since source review")
        sources = {str(source["index"]): source for source in response["sources"]}
        occurrences = [match[1] for match in REFERENCE.finditer(response["response"]) if match[1] in sources]
        labels = review["supports_claim"]
        if len(labels) != len(occurrences) or any(type(label) is not bool and label != UNCERTAIN for label in labels):
            raise ValueError(f"{case_id}: source review needs one boolean or uncertain label per valid citation occurrence")
        uncertain = labels.count(UNCERTAIN)
        uncertain_citations += uncertain
        total_citations += len(labels) - uncertain
        correct_citations += sum(label is True for label in labels)
        if case["type"] == "unsupported":
            negative += 1
            passed = (response["abstained"] and response["status"] == "abstained" and not occurrences
                      and not sources and response["response"] == ABSTAIN_TEXT)
            correct_refusals += passed
        else:
            positive += 1
            false_refusals += bool(response["abstained"])
            expected_parents = set(case["expected_doc_ids"])
            expected_headings = set(case.get("expected_heading_paths", []))
            passed = response["status"] == "success" and bool(occurrences) and all(
                label is not False and sources[index]["parent_id"] in expected_parents
                and (not expected_headings or sources[index]["heading_path"] in expected_headings)
                for index, label in zip(occurrences, labels, strict=True)
            )
        outcomes[case_id] = None if passed and uncertain else bool(passed)

    return {"citation_accuracy": (correct_citations, total_citations),
            "uncertain_citations": uncertain_citations,
            "correct_abstention_rate": (correct_refusals, negative),
            "false_abstention_rate": (false_refusals, positive), "case_pass": outcomes}


def _successful_rows(captured: dict):
    return (row for row in captured["cases"] if row.get("http_status", 200) == 200)


def _is_refusal(row: dict, *, span_unsupported: bool = False) -> bool:
    return row.get("response", {}).get("abstained") is True or span_unsupported


def trace_metrics(captured: dict) -> tuple[int, int, list[float], int]:
    passed = total = refused = 0
    utilization = []
    for row in _successful_rows(captured):
        for span in row.get("trace", []):
            if span.get("kind") != "citation_validation":
                continue
            attributes = span["attributes"]
            if "verbatim_passed" in attributes and "verbatim_total" in attributes:
                passed += attributes["verbatim_passed"]
                total += attributes["verbatim_total"]
            if _is_refusal(row, span_unsupported=attributes.get("unsupported") is True):
                refused += 1
            elif "context_utilization" in attributes:
                utilization.append(attributes["context_utilization"])
    return passed, total, utilization, refused


def coverage_metrics(captured: dict) -> tuple[list[float], list[float], int]:
    answered = []
    measured = []
    refused = 0
    for row in _successful_rows(captured):
        response = row.get("response", {})
        if "verifiable_coverage" not in response:
            continue
        coverage = response["verifiable_coverage"]
        measured.append(coverage)
        if _is_refusal(row):
            refused += 1
        else:
            answered.append(coverage)
    return answered, measured, refused


def print_capture_metrics(suite: dict, captured: dict) -> None:
    print_trace_metrics(captured)
    types = {case["case_id"]: case["type"] for case in suite["cases"]}
    failed = []
    false_refusals = []
    correct_refusals = supported = unsupported = 0
    for row in captured["cases"]:
        case_id = row["case_id"]
        http_status = row.get("http_status", 200)
        if http_status != 200:
            failed.append(f"{case_id}（http {http_status}）")
            continue
        response = row["response"]
        if types[case_id] == "unsupported":
            unsupported += 1
            correct_refusals += (
                response["abstained"] and response["status"] == "abstained"
                and not response["sources"] and response["response"] == ABSTAIN_TEXT
            )
        else:
            supported += 1
            if response["abstained"]:
                false_refusals.append(case_id)

    rate = f"{correct_refusals / unsupported:.2%}" if unsupported else "未定义"
    print(f"正确拒答 {correct_refusals}/{unsupported} = {rate}")
    rate = f"{len(false_refusals) / supported:.2%}" if supported else "未定义"
    suffix = f"（{', '.join(false_refusals)}）" if false_refusals else ""
    print(f"假拒答 {len(false_refusals)}/{supported} = {rate}{suffix}")
    print(f"请求失败 {len(failed)} 条" + (f"：{', '.join(failed)}" if failed else ""))


def print_trace_metrics(captured: dict) -> None:
    passed, total, utilization, refused = trace_metrics(captured)
    rate = f"{passed / total:.2%}" if total else "未定义"
    average = f"{mean(utilization):.4f}" if utilization else "未定义"
    print(f"逐字通过率 {passed}/{total} = {rate}")
    print(f"上下文利用率均值 {average}（{len(utilization)} 个有效样本，{refused} 个拒答样本已排除）")
    coverage, measured, refusals = coverage_metrics(captured)
    if measured:
        average = f"{mean(coverage):.4f}" if coverage else "未定义"
        print(f"可核查覆盖率均值 {average}（{len(coverage)} 条非拒答样本，{refusals} 条拒答已排除）")
        print(f"可核查覆盖率均值 {mean(measured):.4f}（含拒答，{len(measured)} 条 HTTP 200 样本）")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=SUITE)
    parser.add_argument("--responses", type=Path, default=RESULTS / "responses.json")
    parser.add_argument("--annotations", type=Path, default=RESULTS / "annotations.json")
    parser.add_argument("--base-url", help="Capture fresh responses from a running FitQNA server")
    parser.add_argument("--capture", type=Path, help="Destination for fresh responses")
    args = parser.parse_args()
    valid, errors = verify_frozen_manifest()
    if not valid:
        parser.exit(1, "\n".join(errors) + "\n")
    suite = read_json(args.suite)
    if args.base_url or args.capture:
        if not (args.base_url and args.capture):
            parser.error("--base-url and --capture are required together")

        async def fetch() -> dict:
            api_token = os.getenv("CITATION_EVAL_API_TOKEN")
            headers = {"Authorization": f"Bearer {api_token}"} if api_token else {}
            async with httpx.AsyncClient(base_url=args.base_url, headers=headers, timeout=60) as client:
                return await capture_suite(client, suite, fetch_trace=True)

        captured = asyncio.run(fetch())
        write_json(args.capture, captured)
        print(f"Captured {len(suite['cases'])} responses in {args.capture}. Review sources before scoring.")
        print_capture_metrics(suite, captured)
        return

    annotations = read_json(args.annotations)
    captured = read_json(args.responses)
    result = score(suite, captured, annotations)
    for label, key in (("引用准确率", "citation_accuracy"), ("拒答率", "correct_abstention_rate"),
                       ("误拒率", "false_abstention_rate")):
        hits, total = result[key]
        percentage = f"{hits / total:.2%}" if total else "未定义"
        print(f"{label} {hits}/{total} = {percentage}")
    if result["uncertain_citations"]:
        print(f"不确定引用 {result['uncertain_citations']} 条")
    outcomes = result["case_pass"].values()
    pending = sum(passed is None for passed in outcomes)
    print(f"逐题验收 {sum(passed is True for passed in outcomes)}/{len(outcomes) - pending}")
    if pending:
        print(f"逐题验收待定 {pending} 题")
    print(f"标注来源 {annotations['review']}")
    print_capture_metrics(suite, captured)


if __name__ == "__main__":
    main()
