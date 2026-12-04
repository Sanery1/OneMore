"""Re-score reviewed /chat evidence or capture a new batch for source review."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import uuid
from pathlib import Path

import httpx

from bench.cli import ROOT, verify_frozen_manifest
from core.citations import ABSTAIN_TEXT, REFERENCE

SUITE = ROOT / "data/eval/suites/citation_v1.json"
RESULTS = ROOT / "bench/results/citation-v1"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def review_hash(response: dict) -> str:
    evidence = [response["response"], response["sources"]]
    return hashlib.sha256(json.dumps(evidence, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


async def capture_suite(client: httpx.AsyncClient, suite: dict, *, trace_store=None) -> dict:
    run_id = uuid.uuid4().hex

    async def capture_case(case: dict) -> dict:
        case_id = case["case_id"]
        turn_id = f"citation-{run_id}-{case_id}"
        resp = await client.post("/chat", json={
            "message": case["query"], "user_id": "citation-eval",
            "conv_id": turn_id, "client_request_id": turn_id,
        })
        resp.raise_for_status()
        response = resp.json()
        result = {"case_id": case_id, "http_status": resp.status_code, "response": response}
        if trace_store is not None:
            trace = trace_store(response["request_id"])
            result["trace"] = [
                span for span in trace["spans"] if span["kind"] in {"citation_validation", "evidence_gate"}
            ]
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
    outcomes = {}
    for case_id, case in cases.items():
        response, review = rows[case_id], reviews[case_id]
        if review_hash(response) != review["response_sha256"]:
            raise ValueError(f"{case_id}: response or evidence changed since source review")
        sources = {str(source["index"]): source for source in response["sources"]}
        occurrences = [match[1] for match in REFERENCE.finditer(response["response"]) if match[1] in sources]
        labels = review["supports_claim"]
        if len(labels) != len(occurrences) or any(type(label) is not bool for label in labels):
            raise ValueError(f"{case_id}: source review needs one boolean label per valid citation occurrence")
        total_citations += len(labels)
        correct_citations += sum(labels)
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
                label and sources[index]["parent_id"] in expected_parents
                and (not expected_headings or sources[index]["heading_path"] in expected_headings)
                for index, label in zip(occurrences, labels, strict=True)
            )
        outcomes[case_id] = bool(passed)

    return {"citation_accuracy": (correct_citations, total_citations),
            "correct_abstention_rate": (correct_refusals, negative),
            "false_abstention_rate": (false_refusals, positive), "case_pass": outcomes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, default=RESULTS / "responses.json")
    parser.add_argument("--annotations", type=Path, default=RESULTS / "annotations.json")
    parser.add_argument("--base-url", help="Capture fresh responses from a running FitQNA server")
    parser.add_argument("--capture", type=Path, help="Destination for fresh responses")
    args = parser.parse_args()
    valid, errors = verify_frozen_manifest()
    if not valid:
        parser.exit(1, "\n".join(errors) + "\n")
    suite = read_json(SUITE)
    if args.base_url or args.capture:
        if not (args.base_url and args.capture):
            parser.error("--base-url and --capture are required together")

        async def fetch() -> dict:
            api_token = os.getenv("CITATION_EVAL_API_TOKEN")
            headers = {"Authorization": f"Bearer {api_token}"} if api_token else {}
            async with httpx.AsyncClient(base_url=args.base_url, headers=headers, timeout=60) as client:
                return await capture_suite(client, suite)

        write_json(args.capture, asyncio.run(fetch()))
        print(f"Captured {len(suite['cases'])} responses in {args.capture}. Review sources before scoring.")
        return

    annotations = read_json(args.annotations)
    result = score(suite, read_json(args.responses), annotations)
    for label, key in (("引用准确率", "citation_accuracy"), ("拒答率", "correct_abstention_rate"),
                       ("误拒率", "false_abstention_rate")):
        hits, total = result[key]
        percentage = f"{hits / total:.2%}" if total else "未定义"
        print(f"{label} {hits}/{total} = {percentage}")
    print(f"逐题验收 {sum(result['case_pass'].values())}/{len(result['case_pass'])}")
    print(f"标注来源 {annotations['review']}")


if __name__ == "__main__":
    main()
