"""Evidence carried from the knowledge tool into a single answer."""

from dataclasses import dataclass
from math import isfinite
import re

REFERENCE = re.compile(r"\[([+-]?[0-9]+)\]")
ABSTAIN_TEXT = "教材未覆盖这方面内容。你可以换个问法，或补充想了解的动作、饮食场景和具体条件。"
_REFS_AFTER_SENTENCE = re.compile(r"([。！？!?\.])([ \t]*(?:\[[0-9]+\][ \t]*)+)")
_SENTENCE = re.compile(r"(?<=[。！？!?])|(?<=\.)[ \t]+|\n+")
_CITATION_AT_END = re.compile(r"\[[0-9]+\][ \t。！？!?\.\*]*$")
_FREEFORM_SOURCE = re.compile(r"https?://|www\.|《[^》]+》|\]\(", re.IGNORECASE)
_MISSING_COVERAGE = re.compile(
    r"教材未覆盖这方面内容|(?:教材|资料|片段)(?:中|里|中均|里均)?"
    r"(?:没有|未)(?:覆盖|提到|提及|收录|记载|给出|找到|查到)"
)
CITATION_INSTRUCTION = (
    "直接回答用户所问的对象。每个有教材依据的结论独立成句，在句号前注明 [n]。"
    "只输出这些句子，省略标题、开场、额外背景和无出处的适用范围说明。"
    "如果教材未覆盖用户所问的对象，只输出「教材未覆盖这方面内容」。"
    "只使用本轮服务端提供的编号，不能复制原文里的脚注编号，也不得自行创造编号、书名、论文、链接或机构名。"
)


def numbered_evidence(sources: list["RetrievedSource"], start: int = 1) -> list[dict[str, str]]:
    return [
        {"citation": f"[{index}]", "excerpt": source.excerpt}
        for index, source in enumerate(sources, start)
    ]


def offset_references(text: str, count: int, offset: int) -> str:
    mapping = {str(index): f"[{index + offset}]" for index in range(1, count + 1)}
    return REFERENCE.sub(lambda match: mapping.get(match[1], match[0]), text)


@dataclass(frozen=True)
class CitationCheck:
    text: str
    cited: int
    out_of_range: int
    unsupported: bool
    omitted: int = 0


def check_citations(text: str, source_count: int, *, require_evidence: bool) -> CitationCheck:
    indices = {str(index) for index in range(1, source_count + 1)}
    cited = out_of_range = 0

    def strip_unknown(match: re.Match) -> str:
        nonlocal cited, out_of_range
        if match[1] in indices:
            cited += 1
            return match[0]
        out_of_range += 1
        return ""

    clean = REFERENCE.sub(strip_unknown, text)
    if not require_evidence:
        return CitationCheck(clean.strip(), cited, out_of_range, False)
    normalized = _REFS_AFTER_SENTENCE.sub(lambda match: match[2].rstrip() + match[1] + " ", clean)
    sentences = [sentence.strip() for sentence in _SENTENCE.split(normalized)
                 if re.search(r"\w", REFERENCE.sub("", sentence))]
    supported = [
        sentence for sentence in sentences
        if _CITATION_AT_END.search(sentence) and not _FREEFORM_SOURCE.search(sentence)
    ]
    omitted = len(sentences) - len(supported)
    if not supported or _MISSING_COVERAGE.search(clean):
        return CitationCheck("", 0, out_of_range, True, omitted)
    answer = "\n".join(supported) if omitted else clean.strip()
    return CitationCheck(answer, len(REFERENCE.findall(answer)), out_of_range, False, omitted)


@dataclass(frozen=True)
class RetrievedSource:
    doc_title: str
    heading_path: str
    parent_id: str
    score: float
    excerpt: str

    @classmethod
    def from_document(cls, doc: dict) -> "RetrievedSource | None":
        excerpt = str(doc.get("content") or "").strip()[:1200]
        parent_id = str(doc.get("parent_id") or doc.get("document_id") or "").strip()
        title = str(doc.get("title") or "").strip()
        if not (excerpt and parent_id and title):
            return None
        # The original retrieval score is available regardless of the rerank provider.
        score = doc.get("score")
        return cls(
            doc_title=title,
            heading_path=str(doc.get("heading_path") or "").strip(),
            parent_id=parent_id,
            score=float(score) if isinstance(score, (int, float)) and isfinite(score) else 0.0,
            excerpt=excerpt,
        )
