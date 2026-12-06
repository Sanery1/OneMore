"""Validate completed citation labels and prepare a blind repeat sample."""

from dataclasses import dataclass
import json
import random
import re

from generate_sheet import CAPTURE, EXPECTED_OCCURRENCES, RESULTS, ROOT, SHEET, citation_groups, render_sheet
from bench.citation_eval import UNCERTAIN, read_json, review_hash
from core.citations import REFERENCE


ANNOTATIONS = RESULTS / "annotations.json"
RECHECK = RESULTS / "review-recheck.md"
RECHECK_SIZE = 25
RECHECK_SEED = 20261206
CASE = re.compile(r"(?m)^## (CS2_[A-Z][0-9]+)\n\n")
BLOCK = re.compile(r"(?m)^### ")
DECISION = re.compile(r"(?m)^\*\*判定\*\*：(.*)$")
REASON = re.compile(r"(?m)^\*\*理由\*\*：(.*)$")
ERROR_TYPE = re.compile(r"\n\n\*\*错误类型\*\*：([^\n]*)")
BLANK_DECISION = "□ 支持　□ 不支持　□ 不确定"
LABELS = {
    "☑ 支持　□ 不支持　□ 不确定": True,
    "□ 支持　☑ 不支持　□ 不确定": False,
    "□ 支持　□ 不支持　☑ 不确定": UNCERTAIN,
}
ERROR_TYPES = {
    "SCOPE_EXPANSION", "CONDITION_OMISSION", "STRENGTH_OVERSTATEMENT",
    "INSUFFICIENT_EVIDENCE", "INFERENCE_GAP", "DIRECTION_MISMATCH",
}


@dataclass(frozen=True)
class ReviewItem:
    case_id: str
    ordinal: int
    sentence: str
    excerpt: str


def review_sections(text: str) -> dict[str, str]:
    parts = CASE.split(text)
    case_ids = parts[1::2]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("Review sheet contains duplicate case sections")
    return dict(zip(case_ids, parts[2::2], strict=True))


def read_block(block: str, expected: str, case_id: str) -> tuple[bool | str, str, str]:
    marks = DECISION.findall(block)
    notes = REASON.findall(block)
    errors = ERROR_TYPE.findall(block)
    if len(marks) != 1 or marks[0] not in LABELS or len(notes) != 1 or notes[0].strip() in {"", "______"}:
        raise ValueError(f"{case_id}: each block must have one human judgment and a reason")
    label = LABELS[marks[0]]
    if len(errors) > 1 or (errors and label is not False):
        raise ValueError(f"{case_id}: error type belongs to an unsupported citation")
    error = errors[0].strip() if errors else ""
    if error == "______":
        error = ""
    if error and error not in ERROR_TYPES:
        raise ValueError(f"{case_id}: unknown error type {error!r}")

    blank = DECISION.sub(f"**判定**：{BLANK_DECISION}", block)
    blank = REASON.sub("**理由**：______", ERROR_TYPE.sub("", blank))
    if blank.rstrip("\n") != expected.rstrip("\n"):
        raise ValueError(f"{case_id}: citation text, position, or source excerpt changed")
    return label, notes[0], error


def build(capture: dict, review_text: str, reviewed_on: str) -> tuple[dict, list[ReviewItem]]:
    expected = review_sections(render_sheet(capture))
    actual = review_sections(review_text)
    if list(actual) != list(expected):
        raise ValueError("Review sheet case order differs from the frozen citation snapshot")
    cases = {}
    items = []
    for row in capture["cases"]:
        case_id = row["case_id"]
        response = row["response"]
        digest = review_hash(response)
        labels = []
        notes = []
        errors = {}
        sources = {str(source["index"]): source for source in response["sources"]}
        text = response["response"]
        occurrences = [match[1] for match in REFERENCE.finditer(text) if match[1] in sources]
        if case_id in actual:
            header, *blocks = BLOCK.split(actual[case_id])
            _, *expected_blocks = BLOCK.split(expected[case_id])
            if header.strip() != f"**response_sha256**：`{digest}`":
                raise ValueError(f"{case_id}: response hash differs from the captured response")
            groups = citation_groups(text, sources)
            if len(blocks) != len(expected_blocks) or len(blocks) != len(groups):
                raise ValueError(f"{case_id}: review block count differs from the frozen snapshot")
            for block, template, (sentence, index, repeats) in zip(blocks, expected_blocks, groups, strict=True):
                label, note, error = read_block(block, template, case_id)
                for _ in range(repeats):
                    labels.append(label)
                    notes.append(note)
                    ordinal = len(labels)
                    items.append(ReviewItem(case_id, ordinal, sentence, sources[index]["excerpt"]))
                    if error:
                        errors[str(ordinal)] = error

        if len(labels) != len(occurrences) or any(label is None for label in labels):
            raise ValueError(f"{case_id}: expected {len(occurrences)} complete citation judgments")
        cases[case_id] = {"response_sha256": digest, "supports_claim": labels, "notes": notes}
        if errors:
            cases[case_id]["error_types"] = errors

    if len(items) != EXPECTED_OCCURRENCES:
        raise ValueError(f"Expected {EXPECTED_OCCURRENCES} reviewed occurrences, found {len(items)}")
    return {
        "review": f"人工逐条对照教材父块判定，{reviewed_on}",
        "human_verified": True,
        "cases": cases,
    }, items


def sample_items(items: list[ReviewItem]) -> list[ReviewItem]:
    return random.Random(RECHECK_SEED).sample(items, RECHECK_SIZE)


def render_recheck(sample: list[ReviewItem]) -> str:
    sections = [
        "# citation_v2 盲复核清单",
        "请按已冻结的口径逐条独立判定，选中一项并填写理由。复核编号只用于回收结果。",
    ]
    for number, item in enumerate(sample, 1):
        excerpt = "\n".join(f"> {line}" if line else ">" for line in item.excerpt.split("\n"))
        sections.append(
            f"## R{number:02}\n\n**句子**：{item.sentence}\n\n"
            f"**父块原文**：\n\n{excerpt}\n\n"
            f"**判定**：{BLANK_DECISION}\n\n**理由**：______"
        )
    return "\n\n".join(sections) + "\n"


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed-on", required=True, help="Date of human confirmation (YYYY-MM-DD)")
    args = parser.parse_args()
    capture = read_json(CAPTURE)
    suite = read_json(ROOT / "data/eval/suites/citation_v2.json")
    captures = [case["case_id"] for case in capture["cases"]]
    if len(captures) != len(set(captures)) or set(captures) != {case["case_id"] for case in suite["cases"]}:
        raise SystemExit("Captured case IDs differ from the frozen suite")

    annotations, items = build(capture, SHEET.read_text(encoding="utf-8"), args.reviewed_on)
    recheck = render_recheck(sample_items(items))
    if RECHECK.exists() or ANNOTATIONS.exists():
        raise SystemExit("评审产物已存在，请保留原文件")
    with ANNOTATIONS.open("x", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(annotations, ensure_ascii=False, indent=2) + "\n")
    with RECHECK.open("x", encoding="utf-8", newline="\n") as output:
        output.write(recheck)
    print(f"校验通过：{len(captures)} 题、{len(items)} 条引用，盲复核 {RECHECK_SIZE} 条")


if __name__ == "__main__":
    main()
