"""Evidence carried from the knowledge tool into a single answer."""

from dataclasses import dataclass
from math import isfinite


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
