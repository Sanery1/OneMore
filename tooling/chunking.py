"""
可插拔 RAG 文本分片策略（Step 4 分片对照实验 A/B/C/D）。

支持 4 种策略（同一接口统一产出 `ChunkItem`，供短卡片与 50 万字长文档共用）：
  - A (`baseline_500`)   : 固定 500 字按句号硬切、无重叠（Step 2 Before 基线，兼容既有单测）
  - B (`sliding_window`) : 中英文句边界切分 + 80~100 字滑动重叠（Overlap）+ 表格块保护
  - C (`heading_aware`)  : 识别 Markdown / 中文章节标题层级，把完整章节路径拼入每个切片头部
  - D (`parent_child`)   : Small-to-Big 父子分块（260 字精细子块做向量检索，命中后回填 1000 字完整父段落）
"""
from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_CN_CHAPTER_RE = re.compile(
    r"^(第[一二三四五六七八九十百千0-9]+[章节篇部讲]\s*.*|专栏\s*[\d.]+[：:].*|[\d]+(?:\.[\d]+){1,3}\s+\S.*)$"
)
_TABLE_BLOCK_RE = re.compile(r"(<table\b[^>]*>.*?</table>)", re.IGNORECASE | re.DOTALL)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;\n])")

DEFAULT_CHUNKING_STRATEGY = "baseline_500"


@dataclass(frozen=True)
class ChunkItem:
    """标准化切片条目。"""

    content: str
    chunk_index: int
    total_chunks: int
    heading_path: str = ""
    parent_id: str = ""
    parent_content: str = ""
    strategy: str = DEFAULT_CHUNKING_STRATEGY


def _split_sentences_preserve_tables(text: str, max_unit_len: int) -> List[str]:
    """按段落与中英文句边界拆分为原子单元，同时尽量保持 `<table>...</table>` 完整性。"""
    units: List[str] = []
    parts = _TABLE_BLOCK_RE.split(text or "")
    for part in parts:
        if not part or not part.strip():
            continue
        stripped = part.strip()
        if stripped.lower().startswith("<table") and stripped.lower().endswith("</table>"):
            if len(stripped) <= int(max_unit_len * 1.4):
                units.append(stripped)
                continue
            # 超大表格按行拆，避免直接丢弃或截断语义
            rows = re.findall(r"<tr\b[^>]*>.*?</tr>", stripped, flags=re.IGNORECASE | re.DOTALL)
            if rows:
                for r in rows:
                    r_clean = r.strip()
                    if r_clean:
                        units.append(r_clean[:max_unit_len] if len(r_clean) > max_unit_len else r_clean)
                continue

        for para in re.split(r"\n{2,}", stripped):
            para = para.strip()
            if not para:
                continue
            raw_sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s and s.strip()]
            for sent in raw_sents:
                if len(sent) <= max_unit_len:
                    units.append(sent)
                else:
                    for i in range(0, len(sent), max_unit_len):
                        sub = sent[i : i + max_unit_len].strip()
                        if sub:
                            units.append(sub)
    return units


def _pack_units_with_overlap(
    units: Sequence[str],
    *,
    chunk_size: int,
    overlap: int,
) -> List[str]:
    """将原子句子单元按 `chunk_size` 贪心装桶，并在相邻块之间回溯最多 `overlap` 字上下文。"""
    if not units:
        return []
    chunks: List[str] = []
    buf: List[str] = []
    buf_len = 0

    for unit in units:
        u_len = len(unit)
        sep = 1 if buf else 0
        if buf and buf_len + sep + u_len > chunk_size:
            chunks.append("\n".join(buf) if any("<tr" in b or "<table" in b for b in buf) else " ".join(buf))
            if overlap > 0:
                tail: List[str] = []
                tail_len = 0
                for prev in reversed(buf):
                    add_len = len(prev) + (1 if tail else 0)
                    if tail and tail_len + add_len > overlap:
                        break
                    if not tail and len(prev) > overlap:
                        tail.append(prev[-overlap:])
                        tail_len = overlap
                        break
                    tail.insert(0, prev)
                    tail_len += add_len
                # 防止单条过长导致新窗口加上当前句仍然超限而死锁
                while tail and tail_len + 1 + u_len > chunk_size:
                    removed = tail.pop(0)
                    tail_len = sum(len(x) for x in tail) + max(0, len(tail) - 1)
                    if not removed:
                        break
                buf = tail
                buf_len = sum(len(x) for x in buf) + max(0, len(buf) - 1)
            else:
                buf = []
                buf_len = 0
        buf.append(unit)
        buf_len += (1 if len(buf) > 1 else 0) + u_len

    if buf:
        chunks.append("\n".join(buf) if any("<tr" in b or "<table" in b for b in buf) else " ".join(buf))
    return chunks


def _parse_heading_sections(text: str, *, doc_title: str = "") -> List[Tuple[str, str]]:
    """
    解析文本中的 Markdown / 中文章节标题树，返回 `[(heading_path, section_body), ...]`。
    若正文无任何标题结构，则返回单一 `(doc_title, text)`。
    """
    stack: List[Tuple[int, str]] = []
    sections: List[Tuple[str, str]] = []
    cur_lines: List[str] = []

    def _current_path() -> str:
        titles = [t for _, t in stack]
        if doc_title and (not titles or titles[0] != doc_title):
            titles = [doc_title, *titles]
        return " > ".join(t for t in titles if t)

    def _flush() -> None:
        body = "\n".join(cur_lines).strip()
        if body:
            sections.append((_current_path(), body))
        cur_lines.clear()

    for line in (text or "").splitlines():
        stripped = line.strip()
        m_md = _MD_HEADING_RE.match(stripped)
        m_cn = None
        if not m_md and 2 <= len(stripped) <= 48 and not stripped.endswith(("。", "，", "；")):
            m_cn = _CN_CHAPTER_RE.match(stripped)

        if m_md:
            _flush()
            level = len(m_md.group(1))
            heading = m_md.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
        elif m_cn:
            _flush()
            heading = stripped
            level = 2 if heading.startswith("第") else 3
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
        else:
            cur_lines.append(line)

    _flush()
    if not sections and (text or "").strip():
        return [(doc_title.strip(), text.strip())]
    return sections


class ChunkingStrategy(ABC):
    """可插拔分片策略基类。"""

    name: str = "base"

    @abstractmethod
    def chunk(self, text: str, *, title: str = "", document_id: str = "") -> List[ChunkItem]:
        """将输入文档正文切分为标准化 `ChunkItem` 列表。"""


class BaselineFixedChunker(ChunkingStrategy):
    """方案 A（现状基线）：固定 500 字按句号硬切、无重叠。"""

    name = "baseline_500"

    def __init__(self, chunk_size: int = 500) -> None:
        self.chunk_size = max(50, int(chunk_size))

    def chunk_plain(self, text: str) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []
        chunks: List[str] = []
        current = ""
        sentences = text.replace("\n", "。").split("。")
        sentences = [
            sent[i : i + self.chunk_size]
            for sent in sentences
            for i in range(0, len(sent), self.chunk_size)
        ]
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(current) + len(sent) + 1 > self.chunk_size:
                if current:
                    chunks.append(current)
                current = sent
            else:
                current = f"{current}。{sent}" if current else sent
        if current:
            chunks.append(current)
        return chunks

    def chunk(self, text: str, *, title: str = "", document_id: str = "") -> List[ChunkItem]:
        raw = self.chunk_plain(text)
        total = len(raw)
        return [
            ChunkItem(content=ch, chunk_index=idx, total_chunks=total, strategy=self.name)
            for idx, ch in enumerate(raw)
        ]


class SlidingWindowChunker(ChunkingStrategy):
    """方案 B（重叠滑窗）：中英文句边界切分 + 相邻块重叠 + 表格完整保护。"""

    name = "sliding_window"

    def __init__(self, chunk_size: int = 500, overlap: int = 100) -> None:
        self.chunk_size = max(80, int(chunk_size))
        self.overlap = max(0, min(self.chunk_size // 2, int(overlap)))

    def chunk(self, text: str, *, title: str = "", document_id: str = "") -> List[ChunkItem]:
        if not (text or "").strip():
            return []
        if len(text) <= self.chunk_size:
            return [ChunkItem(content=text.strip(), chunk_index=0, total_chunks=1, strategy=self.name)]
        units = _split_sentences_preserve_tables(text, max_unit_len=self.chunk_size)
        raw = _pack_units_with_overlap(units, chunk_size=self.chunk_size, overlap=self.overlap)
        total = len(raw)
        return [
            ChunkItem(content=ch, chunk_index=idx, total_chunks=total, strategy=self.name)
            for idx, ch in enumerate(raw)
        ]


class HeadingAwareChunker(ChunkingStrategy):
    """方案 C（结构/标题感知分块）：按章节切分并在每个切片头部注入完整章节路径。"""

    name = "heading_aware"

    def __init__(self, chunk_size: int = 550, overlap: int = 90) -> None:
        self.chunk_size = max(100, int(chunk_size))
        self.overlap = max(0, min(self.chunk_size // 2, int(overlap)))

    def chunk(self, text: str, *, title: str = "", document_id: str = "") -> List[ChunkItem]:
        if not (text or "").strip():
            return []
        sections = _parse_heading_sections(text, doc_title=title.strip())
        out_pairs: List[Tuple[str, str]] = []
        for heading_path, body in sections:
            prefix = f"【章节】{heading_path}\n" if heading_path else ""
            body_budget = max(100, self.chunk_size - len(prefix))
            units = _split_sentences_preserve_tables(body, max_unit_len=body_budget)
            packed = _pack_units_with_overlap(units, chunk_size=body_budget, overlap=min(self.overlap, body_budget // 3))
            if not packed:
                continue
            for seg in packed:
                out_pairs.append((heading_path, f"{prefix}{seg}"))

        total = len(out_pairs)
        return [
            ChunkItem(
                content=content,
                chunk_index=idx,
                total_chunks=total,
                heading_path=heading_path,
                strategy=self.name,
            )
            for idx, (heading_path, content) in enumerate(out_pairs)
        ]


class ParentChildChunker(ChunkingStrategy):
    """
    方案 D（父子分块 Small-to-Big）：
      - 子块（260 字 + 50 字重叠，带章节路径）写入向量索引，提高局部精准匹配；
      - 父块（1000 字结构感知完整段落）存于 metadata，命中子块后按 parent_id 去重并回填完整父段落给重排和 Agent。
    """

    name = "parent_child"

    def __init__(
        self,
        parent_chunk_size: int = 1000,
        parent_overlap: int = 100,
        child_chunk_size: int = 260,
        child_overlap: int = 50,
    ) -> None:
        self.parent_chunk_size = max(300, int(parent_chunk_size))
        self.parent_overlap = max(0, min(self.parent_chunk_size // 3, int(parent_overlap)))
        self.child_chunk_size = max(100, int(child_chunk_size))
        self.child_overlap = max(0, min(self.child_chunk_size // 3, int(child_overlap)))

    def chunk(self, text: str, *, title: str = "", document_id: str = "") -> List[ChunkItem]:
        if not (text or "").strip():
            return []
        doc_key = (document_id or title or "doc").strip()
        sections = _parse_heading_sections(text, doc_title=title.strip())

        parent_records: List[Tuple[str, str, str]] = []  # (heading_path, prefix, body)
        for heading_path, body in sections:
            prefix = f"【章节】{heading_path}\n" if heading_path else ""
            parent_budget = max(200, self.parent_chunk_size - len(prefix))
            units = _split_sentences_preserve_tables(body, max_unit_len=parent_budget)
            packed_parents = _pack_units_with_overlap(
                units, chunk_size=parent_budget, overlap=min(self.parent_overlap, parent_budget // 3)
            )
            for p_body in packed_parents:
                parent_records.append((heading_path, prefix, p_body))

        temp_items: List[Tuple[str, str, str, str]] = []  # (child_content, heading_path, parent_id, parent_full)
        for p_idx, (heading_path, prefix, p_body) in enumerate(parent_records):
            parent_id = f"{doc_key}:p{p_idx}"
            parent_full = f"{prefix}{p_body}"
            if len(parent_full) <= self.child_chunk_size:
                temp_items.append((parent_full, heading_path, parent_id, parent_full))
                continue

            child_budget = max(80, self.child_chunk_size - len(prefix))
            child_units = _split_sentences_preserve_tables(p_body, max_unit_len=child_budget)
            packed_children = _pack_units_with_overlap(
                child_units, chunk_size=child_budget, overlap=min(self.child_overlap, child_budget // 3)
            )
            if not packed_children:
                temp_items.append((parent_full[: self.child_chunk_size], heading_path, parent_id, parent_full))
                continue
            for c_body in packed_children:
                temp_items.append((f"{prefix}{c_body}", heading_path, parent_id, parent_full))

        total = len(temp_items)
        return [
            ChunkItem(
                content=child_text,
                chunk_index=idx,
                total_chunks=total,
                heading_path=heading_path,
                parent_id=parent_id,
                parent_content=parent_full,
                strategy=self.name,
            )
            for idx, (child_text, heading_path, parent_id, parent_full) in enumerate(temp_items)
        ]


def build_chunking_strategy(name: Optional[str] = None, **kwargs: Any) -> ChunkingStrategy:
    """按名称构建分片器：baseline_500 | sliding_window | heading_aware | parent_child。"""
    raw = (name if name is not None else os.getenv("RAG_CHUNKING_STRATEGY", DEFAULT_CHUNKING_STRATEGY)).strip().lower()
    key = raw or DEFAULT_CHUNKING_STRATEGY
    aliases = {
        "a": "baseline_500",
        "baseline": "baseline_500",
        "fixed": "baseline_500",
        "baseline_500": "baseline_500",
        "b": "sliding_window",
        "overlap": "sliding_window",
        "sliding": "sliding_window",
        "sliding_window": "sliding_window",
        "c": "heading_aware",
        "heading": "heading_aware",
        "heading_aware": "heading_aware",
        "d": "parent_child",
        "small_to_big": "parent_child",
        "parent_child": "parent_child",
    }
    canonical = aliases.get(key)
    if canonical == "baseline_500":
        return BaselineFixedChunker(**kwargs)
    if canonical == "sliding_window":
        return SlidingWindowChunker(**kwargs)
    if canonical == "heading_aware":
        return HeadingAwareChunker(**kwargs)
    if canonical == "parent_child":
        return ParentChildChunker(**kwargs)
    raise ValueError(
        f"不支持的分片策略: {name!r}，可选值: baseline_500, sliding_window, heading_aware, parent_child"
    )


def expand_parent_chunks(items: Sequence[Dict[str, Any]], *, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Small-to-Big 父子回填：
      - 若命中的切片携带 `parent_id` 与 `parent_content`，按 `parent_id` 去重保留最高分，
        将展示与重排正文替换为完整 `parent_content`，并在 `matched_child_content` 中保留命中子块摘要。
      - 非 parent_child 策略的切片原样透传。
    """
    out: List[Dict[str, Any]] = []
    seen_parents: Dict[str, int] = {}

    for item in items:
        if not isinstance(item, dict):
            continue
        parent_id = str(item.get("parent_id") or "").strip()
        parent_content = str(item.get("parent_content") or "")
        if parent_id and parent_content:
            if parent_id in seen_parents:
                existing_idx = seen_parents[parent_id]
                prev_score = float(out[existing_idx].get("score") or 0.0)
                cur_score = float(item.get("score") or 0.0)
                if cur_score > prev_score:
                    out[existing_idx]["score"] = item.get("score")
                    out[existing_idx]["matched_child_content"] = str(item.get("content") or "")[:200]
                continue
            cloned = dict(item)
            cloned["matched_child_content"] = str(item.get("content") or "")[:200]
            cloned["content"] = parent_content
            cloned.pop("parent_content", None)
            seen_parents[parent_id] = len(out)
            out.append(cloned)
        else:
            out.append(dict(item))

    if top_k is not None and top_k > 0:
        return out[:top_k]
    return out
