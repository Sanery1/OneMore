"""Generate the human review sheet for the frozen citation_v2 run 4 capture."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bench.citation_eval import read_json, review_hash
from core.citations import REFERENCE, _split_sentences


RESULTS = ROOT / "bench/results/citation-v2"
CAPTURE = RESULTS / "responses-run-4.json"
SHEET = RESULTS / "review-sheet.md"
EXPECTED_OCCURRENCES = 106

STANDARD = """**判定单位**：正文里的一个 `[n]` 标记，和它所在的那一句话。

**唯一要回答的问题**：第 n 号父块的原文，能不能支撑这句话的**主要主张**？

| 结论 | 含义 |
|---|---|
| **支持** | 父块中有内容能推出这句话的结论。**允许措辞不同**，但事实、方向、条件必须一致。 |
| **不支持** | 父块里没有相关内容；或沾边但推不出；或方向相反；或漏掉关键限定使意思变了。 |
| **不确定** | 父块被截断、指代不明、需要专业判断。**单独计数，不并入任何一边。** |

**六条防止标准漂移的规则：**

1. **看主张，不看措辞。** 句子说“不会”，原文说“通常会”——方向不同，判不支持。
2. **条件不能丢。** 原文说“空腹状态下”，句子省掉了这个前提，判不支持。
3. **一句多引用，逐条判。** `[1][2]` 各自独立，不能因为一条对就都算对。
4. **不确定 ≠ 不支持。** 不确定单独记，最后单独报。
5. **只问原文撑不撑，不问模型说得好不好。** 哪怕这句话本身很漂亮、很正确，只要父块里找不到依据，就是不支持。
6. **标准一旦开始就一路到底。** 中途觉得标准有问题，**停下来找顾问，不要自己回头重标**——前后两套标准混在一起，这批标注就废了。"""


def citation_groups(text: str, sources: dict[str, dict]) -> list[tuple[str, str, int]]:
    """Group identical consecutive markers for display, within each sentence."""
    groups: list[tuple[str, str, int]] = []
    for sentence in _split_sentences(text):
        previous = None
        for match in REFERENCE.finditer(sentence):
            index = match[1]
            if index not in sources:
                continue
            if previous is not None and previous[1] == index and not sentence[previous.end():match.start()].strip():
                claim, _, count = groups[-1]
                groups[-1] = (claim, index, count + 1)
            else:
                groups.append((sentence.strip(), index, 1))
            previous = match
    return groups


def render_sheet(capture: dict) -> str:
    sections = []
    total = 0
    group_count = 0
    for row in capture["cases"]:
        response = row["response"]
        if row.get("http_status", 200) != 200 or response["abstained"]:
            continue
        case_id = row["case_id"]
        text = response["response"]
        sources = {str(source["index"]): source for source in response["sources"]}
        # The scorer validates one label per occurrence, including repeats.
        occurrences = [match[1] for match in REFERENCE.finditer(text) if match[1] in sources]
        count = len(occurrences)
        if not count:
            continue
        groups = citation_groups(text, sources)
        if [index for _, index, repeats in groups for _ in range(repeats)] != occurrences:
            raise ValueError(f"{case_id}: display groups do not match the scorer's citation order")
        digest = review_hash(response)
        print(f"{case_id} {count} {digest[:8]}")
        total += count
        group_count += len(groups)

        blocks = [f"## {case_id}\n\n**response_sha256**：`{digest}`"]
        first = 1
        for sentence, index, repeats in groups:
            last = first + repeats - 1
            ordinal = str(first) if repeats == 1 else f"{first}–{last}"
            marker = f"[{index}]" if repeats == 1 else f"[{index}]×{repeats}"
            source = sources[index]
            excerpt = "\n".join(f"> {line}" if line else ">" for line in source["excerpt"].split("\n"))
            blocks.append(
                f"### {case_id} · 第 {ordinal} 条（共 {count} 条）\n\n"
                f"**句子**：{sentence}\n\n"
                f"**引用**：{marker} → `{source['parent_id']}`\n\n"
                f"**章节**：{source['heading_path']}\n\n"
                f"**父块原文**：\n\n{excerpt}\n\n"
                "**判定**：□ 支持　□ 不支持　□ 不确定\n\n"
                "**理由**：______"
            )
            first = last + 1
        sections.append("\n\n".join(blocks))

    print(f"合计 {len(sections)} 题、{total} 条引用、{group_count} 个标注块")
    if total != EXPECTED_OCCURRENCES:
        raise ValueError(f"预计 {EXPECTED_OCCURRENCES} 条引用，实际 {total} 条，停止生成清单")

    header = (
        "# citation_v2 引用忠实度人工标注清单\n\n"
        f"## 判定标准\n\n{STANDARD}\n\n"
        f"本清单对应 `{CAPTURE.name}`，共 {len(sections)} 题、{total} 条引用。"
        "同一句里的连续重复编号用 × 标出，一个判定和理由将按出现次数回填。"
        "标注时将选中项的 □ 改为 ☑，并把理由栏的下划线替换为你的理由。"
    )
    return "\n\n".join([header, *sections]) + "\n"


def main() -> None:
    if SHEET.exists():
        raise SystemExit(f"清单已存在，保留其内容：{SHEET}")
    sheet = render_sheet(read_json(CAPTURE))
    with SHEET.open("x", encoding="utf-8", newline="\n") as output:
        output.write(sheet)


if __name__ == "__main__":
    main()
