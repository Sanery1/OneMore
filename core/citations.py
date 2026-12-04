"""Evidence carried from the knowledge tool into a single answer."""

from dataclasses import dataclass
from math import isfinite
import re

REFERENCE = re.compile(r"\[([+-]?[0-9]+)\]")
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
