"""Evidence carried from the knowledge tool into a single answer."""

from dataclasses import dataclass
from math import isfinite
import re

REFERENCE = re.compile(r"\[([+-]?[0-9]+)\]")
ABSTAIN_TEXT = "教材未覆盖这方面内容。你可以换个问法，或补充想了解的动作、饮食场景和具体条件。"
_REFS_AFTER_SENTENCE = re.compile(r"([。！？!?；;])([ \t]*(?:\[[0-9]+\][ \t]*)+)")
_SENTENCE = re.compile(r"[。！？!?；;\n]+|(?<=\.)[ \t]+")
_FREEFORM_SOURCE = re.compile(r"https?://|www\.|《[^》]+》|\]\(", re.IGNORECASE)
CITATION_INSTRUCTION = (
    "每个教材事实单独成句，在句末标注对应的 [n]。只使用本轮服务端提供的编号，"
    "没有来源支持的内容不得陈述。不得自行创造编号、书名、论文、链接或机构名。"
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
    sentences = _SENTENCE.split(_REFS_AFTER_SENTENCE.sub(r"\2\1", clean))
    uncited = any(
        re.search(r"\w", REFERENCE.sub("", sentence)) and not REFERENCE.search(sentence)
        for sentence in sentences
    )
    unsupported = require_evidence and (cited == 0 or uncited or bool(_FREEFORM_SOURCE.search(clean)))
    return CitationCheck(clean.strip(), cited, out_of_range, unsupported)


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
