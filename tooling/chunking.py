"""
可插拔 RAG 文本分片策略（Step 4 分片对照实验 A/B/C/D）。

支持 4 种策略（同一接口统一产出 `ChunkItem`，供短卡片与 50 万字长文档共用）：
  - A (`baseline_500`)   : 固定 500 字按句号硬切、无重叠（Step 2 Before 基线，兼容既有单测）
  - B (`sliding_window`) : 中英文句边界切分 + 80~100 字滑动重叠（Overlap）+ 表格块保护
  - C (`heading_aware`)  : 识别 Markdown / 中文章节标题层级，把完整章节路径拼入每个切片头部
  - D (`parent_child`)   : Small-to-Big 无冗余父子分块（260 字精细子块做向量检索，仅存子块正文与 4 个轻量偏移字段，命中后批量捞取兄弟子块按偏移无缝拼接还原完整父段落）
"""
from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_CN_CHAPTER_RE = re.compile(
    r"^(第[一二三四五六七八九十百千0-9]+[章节篇部讲]\s*.*|专栏\s*[\d.]+[：:].*|[\d]+(?:\.[\d]+){1,3}\s+\S.*)$"
)
_TABLE_BLOCK_RE = re.compile(r"(<table\b[^>]*>.*?</table>)", re.IGNORECASE | re.DOTALL)
_TR_BLOCK_RE = re.compile(r"<tr\b[^>]*>.*?</tr>", re.IGNORECASE | re.DOTALL)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;\n])")
_CONTIGUOUS_SENT_RE = re.compile(r"[^。！？!?；;\n]*[。！？!?；;\n]+\s*|[^。！？!?；;\n]+")

DEFAULT_CHUNKING_STRATEGY = "baseline_500"
PARENT_CHILD_SCHEMA_VERSION = "sibling_stitch_v2"


@dataclass(frozen=True)
class ChunkItem:
    """标准化切片条目。"""

    content: str
    chunk_index: int
    total_chunks: int
    heading_path: str = ""
    parent_id: str = ""
    parent_content: str = ""
    child_index: int = 0
    prefix_len: int = 0
    overlap_chars: int = 0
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


def _split_contiguous_spans(text: str, max_unit_len: int) -> List[Tuple[int, int]]:
    """
    将文本无损划分为连续不重叠区间 `[(start, end), ...]`，尽量对齐句边界与表格边界，
    用于 `parent_child` 无冗余兄弟子块偏移量无缝拼接。
    """
    n = len(text)
    if n == 0:
        return []
    max_len = max(1, int(max_unit_len))
    spans: List[Tuple[int, int]] = []

    def _emit_plain(s: int, e: int) -> None:
        if s >= e:
            return
        seg = text[s:e]
        for m in _CONTIGUOUS_SENT_RE.finditer(seg):
            ms, me = s + m.start(), s + m.end()
            if me - ms <= max_len:
                spans.append((ms, me))
            else:
                for p in range(ms, me, max_len):
                    spans.append((p, min(me, p + max_len)))

    pos = 0
    for tm in _TABLE_BLOCK_RE.finditer(text):
        ts, te = tm.start(), tm.end()
        if ts > pos:
            _emit_plain(pos, ts)
        if te - ts <= int(max_len * 1.4):
            spans.append((ts, te))
        else:
            tpos = ts
            for rm in _TR_BLOCK_RE.finditer(text, ts, te):
                rs, re_ = rm.start(), rm.end()
                if rs > tpos:
                    for p in range(tpos, rs, max_len):
                        spans.append((p, min(rs, p + max_len)))
                if re_ - rs <= max_len:
                    spans.append((rs, re_))
                else:
                    for p in range(rs, re_, max_len):
                        spans.append((p, min(re_, p + max_len)))
                tpos = re_
            if tpos < te:
                for p in range(tpos, te, max_len):
                    spans.append((p, min(te, p + max_len)))
        pos = te

    if pos < n:
        _emit_plain(pos, n)
    return spans


def _pack_contiguous_spans(
    spans: Sequence[Tuple[int, int]],
    *,
    chunk_size: int,
    overlap: int,
) -> List[Tuple[int, int, int]]:
    """
    将连续区间打包为 `[(start, end, overlap_chars), ...]`：
      - 第 0 块 `overlap_chars == 0`；
      - 第 k 块 `overlap_chars == prev_end - start`，按偏移剥离后逐字符无损还原原父段落。
    """
    if not spans:
        return []
    out: List[Tuple[int, int, int]] = []
    i = 0
    total = len(spans)
    prev_start = -1
    prev_end = 0

    while i < total:
        next_span_len = spans[i][1] - spans[i][0]
        if not out:
            c_start = spans[i][0]
            ov_chars = 0
        else:
            eff_ov = min(overlap, max(0, chunk_size - next_span_len))
            c_start = prev_end
            if eff_ov > 0:
                best_boundary: Optional[int] = None
                for j in range(i - 1, -1, -1):
                    cand = spans[j][0]
                    if cand <= prev_start:
                        break
                    if prev_end - cand <= eff_ov:
                        best_boundary = cand
                    else:
                        break
                if best_boundary is not None:
                    c_start = best_boundary
                else:
                    char_cand = max(prev_start + 1, prev_end - eff_ov)
                    if char_cand < prev_end:
                        c_start = char_cand
            ov_chars = prev_end - c_start

        c_end = spans[i][1]
        i += 1
        while i < total and (spans[i][1] - c_start) <= chunk_size:
            c_end = spans[i][1]
            i += 1

        out.append((c_start, c_end, ov_chars))
        prev_start = c_start
        prev_end = c_end

    return out


class ParentChildChunker(ChunkingStrategy):
    """
    方案 D（无冗余父子分块 Small-to-Big / Sibling Stitching）：
      - 父块沿用「标题小节优先 + 超长小节 1000 字封顶安全阀」原则，避免单节上万字撑爆重排与上下文；
      - 数据库仅存子块正文（260 字 + 50 字重叠，带章节路径）与 4 个轻量偏移字段
        （`parent_id` / `child_index` / `prefix_len` / `overlap_chars`），不再冗余保存 `parent_content`（省 ~75% 空间）；
      - 检索命中子块后按 `parent_id` 批量捞取兄弟子块，按 `child_index` 排序并剥离章节前缀与 `overlap_chars`，
        零重复、零缺字还原完整父段落。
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
                p_clean = p_body.strip()
                if p_clean:
                    parent_records.append((heading_path, prefix, p_clean))

        # (child_text, heading_path, parent_id, child_index, prefix_len, overlap_chars)
        temp_items: List[Tuple[str, str, str, int, int, int]] = []
        for p_idx, (heading_path, prefix, p_body) in enumerate(parent_records):
            parent_id = f"{doc_key}:p{p_idx}"
            prefix_len = len(prefix)
            parent_full = f"{prefix}{p_body}"
            if len(parent_full) <= self.child_chunk_size:
                temp_items.append((parent_full, heading_path, parent_id, 0, prefix_len, 0))
                continue

            child_budget = max(80, self.child_chunk_size - prefix_len)
            spans = _split_contiguous_spans(p_body, max_unit_len=child_budget)
            packed_spans = _pack_contiguous_spans(
                spans,
                chunk_size=child_budget,
                overlap=min(self.child_overlap, child_budget // 3),
            )
            if not packed_spans:
                temp_items.append((parent_full, heading_path, parent_id, 0, prefix_len, 0))
                continue
            for c_idx, (c_start, c_end, ov_chars) in enumerate(packed_spans):
                c_body = p_body[c_start:c_end]
                temp_items.append((f"{prefix}{c_body}", heading_path, parent_id, c_idx, prefix_len, ov_chars))

        total = len(temp_items)
        return [
            ChunkItem(
                content=child_text,
                chunk_index=idx,
                total_chunks=total,
                heading_path=heading_path,
                parent_id=parent_id,
                parent_content="",
                child_index=child_idx,
                prefix_len=prefix_len,
                overlap_chars=ov_chars,
                strategy=self.name,
            )
            for idx, (child_text, heading_path, parent_id, child_idx, prefix_len, ov_chars) in enumerate(temp_items)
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


def stitch_parent_children(siblings: Sequence[Dict[str, Any]]) -> str:
    """
    将同一 `parent_id` 下的全部兄弟子块按 `child_index` 排序后，剥离重复章节前缀（`prefix_len`）
    与相邻块重叠字符（`overlap_chars`），零重复、零缺字还原完整父段落。
    """
    if not siblings:
        return ""

    by_idx: Dict[int, Dict[str, Any]] = {}
    for row in siblings:
        if not isinstance(row, dict):
            continue
        c_idx = int(row.get("child_index", row.get("chunk", 0)) or 0)
        if c_idx not in by_idx:
            by_idx[c_idx] = row

    ordered_keys = sorted(by_idx.keys())
    if not ordered_keys:
        return ""

    first = by_idx[ordered_keys[0]]
    first_text = str(first.get("content") or "")
    first_prefix_len = max(0, min(len(first_text), int(first.get("prefix_len") or 0)))
    prefix = first_text[:first_prefix_len]
    parts: List[str] = [prefix] if prefix else []

    prev_c_idx: Optional[int] = None
    for pos, c_idx in enumerate(ordered_keys):
        row = by_idx[c_idx]
        text = str(row.get("content") or "")
        p_len = max(0, min(len(text), int(row.get("prefix_len") or 0)))
        body = text[p_len:]
        if pos == 0:
            parts.append(body)
        elif prev_c_idx is not None and c_idx == prev_c_idx + 1:
            ov = max(0, min(len(body), int(row.get("overlap_chars") or 0)))
            parts.append(body[ov:])
        else:
            # 异常缺块兜底：不按前块偏移裁切，防止丢字
            if parts and body and not parts[-1].endswith("\n"):
                parts.append("\n")
            parts.append(body)
        prev_c_idx = c_idx

    return "".join(parts)


def fetch_parent_siblings_from_collection(
    collection: Any,
    parent_ids: Sequence[str],
) -> Dict[str, List[Dict[str, Any]]]:
    """
    通过 ChromaDB `collection.get(where={"parent_id": {"$in": ...}})` 一次批量捞回指定父块的全部兄弟子块。
    """
    unique_pids = list(dict.fromkeys(str(p).strip() for p in parent_ids if str(p or "").strip()))
    if not unique_pids or collection is None or not hasattr(collection, "get"):
        return {}

    where_filter: Dict[str, Any] = (
        {"parent_id": unique_pids[0]}
        if len(unique_pids) == 1
        else {"parent_id": {"$in": unique_pids}}
    )
    res = collection.get(where=where_filter, include=["documents", "metadatas"])
    docs = (res or {}).get("documents") or []
    metas = (res or {}).get("metadatas") or []

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for doc, meta in zip(docs, metas):
        m = meta or {}
        pid = str(m.get("parent_id") or "").strip()
        if not pid:
            continue
        grouped.setdefault(pid, []).append({
            "content": str(doc or ""),
            "child_index": int(m.get("child_index", m.get("chunk_index", 0)) or 0),
            "prefix_len": int(m.get("prefix_len") or 0),
            "overlap_chars": int(m.get("overlap_chars") or 0),
        })
    return grouped


def expand_parent_chunks(
    items: Sequence[Dict[str, Any]],
    *,
    top_k: Optional[int] = None,
    sibling_fetcher: Optional[Callable[[Sequence[str]], Dict[str, List[Dict[str, Any]]]]] = None,
) -> List[Dict[str, Any]]:
    """
    Small-to-Big 父子回填（支持无冗余 Sibling Stitching + 兼容旧版 `parent_content`）：
      1. 对携带 `parent_id` 的命中切片按 `parent_id` 去重并保留最高分；
      2. 若未冗余携带 `parent_content` 且提供 `sibling_fetcher`，对截断后保留的 Top-K 父块
         批量捞取兄弟子块并按 `(child_index, prefix_len, overlap_chars)` 无缝拼接还原完整父段落；
      3. 若携带旧版 `parent_content`，直接回填并剔除冗余字段；
      4. 非 parent_child 策略的切片原样透传。
    """
    out: List[Dict[str, Any]] = []
    seen_parents: Dict[str, int] = {}

    for item in items:
        if not isinstance(item, dict):
            continue
        parent_id = str(item.get("parent_id") or "").strip()
        if parent_id:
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
            legacy_parent = str(cloned.pop("parent_content", "") or "")
            if legacy_parent:
                cloned["content"] = legacy_parent
                cloned["_parent_resolved"] = True
            seen_parents[parent_id] = len(out)
            out.append(cloned)
        else:
            out.append(dict(item))

    if top_k is not None and top_k > 0:
        out = out[:top_k]

    # 对 Top-K 中尚未展开的 parent_id 一次性批量捞取兄弟子块拼接
    need_pids: List[str] = [
        str(row["parent_id"])
        for row in out
        if row.get("parent_id") and not row.get("_parent_resolved")
    ]
    siblings_map: Dict[str, List[Dict[str, Any]]] = {}
    if need_pids and sibling_fetcher is not None:
        siblings_map = sibling_fetcher(need_pids) or {}

    for row in out:
        resolved = bool(row.pop("_parent_resolved", False))
        pid = str(row.get("parent_id") or "").strip()
        if pid and not resolved:
            sibs = siblings_map.get(pid)
            if sibs:
                stitched = stitch_parent_children(sibs)
                if stitched:
                    row["content"] = stitched
        # 清理仅用于拼接的内部偏移元数据，保持返回字段简洁
        row.pop("child_index", None)
        row.pop("prefix_len", None)
        row.pop("overlap_chars", None)

    return out
