"""
20 万字训练长文档隔离知识库与测试集构建工具（Step 2）

设计目标：
  1. 严格隔离：长文档默认导入独立持久化目录 `data/chroma_longdoc` 与独立 Collection
     （如 `rag_eval_longdoc_v1`），绝不污染线上 27 条知识卡片的 `fitness_knowledge_v1`。
  2. 诚实基线：默认严格沿用 `tooling/knowledge_base.py` 现状的固定 500 字句号硬切分片逻辑，
     同时预留 `chunk_strategy` 扩展口，供 Step 4 对比重叠滑窗 / 标题感知 / 父子分块。
  3. 测试集草稿辅助：按文档章节与长度均匀抽样生成 40~60 条长文档检索金标草稿
     （含 expected_doc_ids / expected_titles / expected_chunk_keywords），供人工快速复审后评测。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import pathlib
import re
from typing import Any, Callable, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

_SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".json", ".pdf", ".docx"}
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_CN_CHAPTER_RE = re.compile(r"^(第[一二三四五六七八九十百千0-9]+[章节篇部讲]|[\d]+(?:\.[\d]+)*\s+\S+)")


def chunk_text_baseline_500(text: str, chunk_size: int = 500) -> List[str]:
    """与 tooling/knowledge_base.py 完全一致的固定 500 字按句号硬切逻辑（Step 2 Before 基线）。"""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []
    chunks: List[str] = []
    current = ""
    sentences = text.replace("\n", "。").split("。")
    sentences = [
        sent[i : i + chunk_size]
        for sent in sentences
        for i in range(0, len(sent), chunk_size)
    ]
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(current) + len(sent) + 1 > chunk_size:
            if current:
                chunks.append(current)
            current = sent
        else:
            current = f"{current}。{sent}" if current else sent
    if current:
        chunks.append(current)
    return chunks


def _infer_topic_from_name(name: str) -> str:
    lower = name.lower()
    if any(k in lower for k in ("营养", "饮食", "nutrition", "diet", "补剂")):
        return "nutrition"
    if any(k in lower for k in ("通用", "作息", "睡眠", "general")):
        return "general"
    return "training"


def read_long_document_file(file_path: pathlib.Path) -> Dict[str, str]:
    """读取单篇长文档（支持 .md/.txt/.json，若环境安装了 pypdf/python-docx 也支持 .pdf/.docx）。"""
    suffix = file_path.suffix.lower()
    inferred_topic = _infer_topic_from_name(file_path.stem)
    if suffix in {".md", ".markdown", ".txt"}:
        content = file_path.read_text(encoding="utf-8", errors="replace")
        return {
            "document_id": file_path.stem,
            "title": file_path.stem,
            "topic": inferred_topic,
            "content": content,
            "source_path": str(file_path),
        }
    if suffix == ".json":
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "content" in raw:
            return {
                "document_id": str(raw.get("document_id") or file_path.stem),
                "title": str(raw.get("title") or file_path.stem),
                "topic": str(raw.get("topic") or "training"),
                "content": str(raw["content"]),
                "source_path": str(file_path),
            }
        raise ValueError(f"JSON 长文档格式需包含 content 字段: {file_path}")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError as ex:
            raise RuntimeError(
                f"读取 PDF 需要 pypdf（pip install pypdf），或先将 {file_path.name} 转为 .md/.txt"
            ) from ex
        reader = PdfReader(str(file_path))
        pages = [(p.extract_text() or "").strip() for p in reader.pages]
        return {
            "document_id": file_path.stem,
            "title": file_path.stem,
            "topic": "training",
            "content": "\n\n".join(p for p in pages if p),
            "source_path": str(file_path),
        }
    if suffix == ".docx":
        try:
            import docx  # type: ignore
        except ImportError as ex:
            raise RuntimeError(
                f"读取 DOCX 需要 python-docx（pip install python-docx），或先将 {file_path.name} 转为 .md/.txt"
            ) from ex
        d = docx.Document(str(file_path))
        text = "\n".join(p.text.strip() for p in d.paragraphs if p.text.strip())
        return {
            "document_id": file_path.stem,
            "title": file_path.stem,
            "topic": "training",
            "content": text,
            "source_path": str(file_path),
        }
    raise ValueError(f"不支持的文件格式: {file_path.suffix}")


def load_long_documents_from_dir(input_dir: pathlib.Path | str) -> List[Dict[str, str]]:
    """扫描目录下所有受支持的长文档文件。"""
    root = pathlib.Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"长文档目录不存在: {root}")
    docs: List[Dict[str, str]] = []
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix.lower() in _SUPPORTED_SUFFIXES:
            docs.append(read_long_document_file(path))
    return docs


class LongDocKnowledgeBase:
    """
    独立隔离的长文档 ChromaDB 评测库。

    使用独立的持久化路径与独立 Collection，绝不读写线上 `fitness_knowledge_v1`。
    """

    def __init__(
        self,
        *,
        chroma_path: str | pathlib.Path = "./data/chroma_longdoc",
        collection_name: str = "rag_eval_longdoc_v1",
        chunker: Optional[Callable[[str], List[str]]] = None,
        batch_size: int = 128,
    ):
        self.chroma_path = pathlib.Path(chroma_path)
        self.chroma_path.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._chunker = chunker or chunk_text_baseline_500
        self.batch_size = max(1, batch_size)
        import chromadb

        self._client = chromadb.PersistentClient(
            path=str(self.chroma_path),
            settings=chromadb.Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Step 2 长文档独立隔离评测集合"},
        )

    def reset_collection(self) -> None:
        """清空并重建隔离测试集合（用于更换分片策略重跑实验）。"""
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Step 2 长文档独立隔离评测集合"},
        )

    def add_documents(self, documents: Sequence[Dict[str, str]]) -> Dict[str, Any]:
        """批量切分并写入长文档，返回导入统计。"""
        total_chunks = 0
        per_doc_stats: List[Dict[str, Any]] = []

        for doc in documents:
            raw_id = str(doc.get("document_id") or doc.get("title") or "").strip()
            title = str(doc.get("title") or raw_id).strip()
            content = str(doc.get("content") or "")
            topic = str(doc.get("topic") or "training")
            if not raw_id or not content.strip():
                continue

            identity = json.dumps(["explicit", raw_id], ensure_ascii=True)
            doc_hash = hashlib.sha256(identity.encode()).hexdigest()
            version = hashlib.sha256(content.encode()).hexdigest()
            chunks = self._chunker(content)
            ids = [f"{doc_hash}:{i}" for i in range(len(chunks))]
            metadatas = [
                {
                    "title": title,
                    "raw_document_id": raw_id,
                    "document_id": doc_hash,
                    "version": version,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    "topic": topic,
                }
                for i in range(len(chunks))
            ]

            for start in range(0, len(chunks), self.batch_size):
                end = start + self.batch_size
                self._collection.upsert(
                    ids=ids[start:end],
                    documents=chunks[start:end],
                    metadatas=metadatas[start:end],
                )

            total_chunks += len(chunks)
            per_doc_stats.append({
                "document_id": raw_id,
                "title": title,
                "char_count": len(content),
                "chunk_count": len(chunks),
            })

        return {
            "collection_name": self.collection_name,
            "chroma_path": str(self.chroma_path),
            "document_count": len(per_doc_stats),
            "total_chunks": total_chunks,
            "documents": per_doc_stats,
        }

    def search(self, query: str, top_k: int = 5, topic: Optional[str] = None) -> List[Dict[str, Any]]:
        count = self._collection.count()
        if not count:
            return []
        results = self._collection.query(
            query_texts=[query],
            n_results=min(top_k, count),
            **({"where": {"topic": topic}} if topic is not None else {}),
        )
        items: List[Dict[str, Any]] = []
        if results["documents"] and results["documents"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                items.append({
                    "title": meta.get("title", ""),
                    "content": doc,
                    "score": round(1.0 - dist, 4),
                    "chunk": meta.get("chunk_index", 0),
                    "document_id": meta.get("document_id", ""),
                    "raw_document_id": meta.get("raw_document_id", ""),
                    "version": meta.get("version", ""),
                    **({"topic": meta["topic"]} if "topic" in meta else {}),
                })
        return items

    async def search_async(self, query: str, top_k: int = 5, topic: Optional[str] = None) -> List[Dict[str, Any]]:
        return await asyncio.to_thread(self.search, query, top_k, topic)

    @property
    def doc_count(self) -> int:
        return self._collection.count()


# ── 长文档测试集草稿抽样工具 ──────────────────────────────────────────────────

def _extract_sections(content: str) -> List[Dict[str, str]]:
    """按 Markdown 标题或中文章节号切分语义段落，若无明显标题则按等距块抽样。"""
    sections: List[Dict[str, str]] = []
    cur_heading = "正文"
    cur_lines: List[str] = []

    for line in content.splitlines():
        stripped = line.strip()
        m_md = _HEADING_RE.match(stripped)
        m_cn = _CN_CHAPTER_RE.match(stripped) if not m_md and len(stripped) <= 45 else None
        if m_md or m_cn:
            body = "\n".join(cur_lines).strip()
            if len(body) >= 120:
                sections.append({"heading": cur_heading, "body": body})
            cur_heading = m_md.group(2).strip() if m_md else stripped
            cur_lines = []
        else:
            cur_lines.append(line)

    tail = "\n".join(cur_lines).strip()
    if len(tail) >= 120:
        sections.append({"heading": cur_heading, "body": tail})

    if len(sections) < 10:
        # 标题较少时按每 ~2000 字等距切片兜底
        step = max(1200, len(content) // 30) if content else 1200
        sections = []
        for idx, start in enumerate(range(0, len(content), step)):
            seg = content[start : start + step].strip()
            if len(seg) >= 120:
                first_line = seg.splitlines()[0][:36].strip()
                sections.append({"heading": first_line or f"片段 {idx + 1}", "body": seg})
    return sections


def _pick_keywords(heading: str, body: str, limit: int = 3) -> List[str]:
    """提取可用于段落级命中的代表性关键词（中英文专业词优先）。"""
    candidates: List[str] = []
    for token in re.findall(r"[A-Za-z][A-Za-z0-9\-/]{2,20}|[\u4e00-\u9fff]{3,8}", f"{heading} {body[:400]}"):
        if token not in candidates and token not in {"注意事项", "训练方法", "一般来说", "可以通"}:
            candidates.append(token)
        if len(candidates) >= limit:
            break
    return candidates


def generate_longdoc_suite_draft(
    documents: Sequence[Dict[str, str]],
    *,
    target_cases: int = 50,
    suite_name: str = "rag_longdoc_v1",
) -> Dict[str, Any]:
    """
    基于导入的 20 万字长文档均匀抽样生成长文档检索金标测试集草稿（40~60 条），
    覆盖：章节概念+注意事项、跨段细节与长尾术语。
    """
    pool: List[Dict[str, Any]] = []
    for doc in documents:
        secs = _extract_sections(doc["content"])
        for sec in secs:
            pool.append({
                "document_id": doc["document_id"],
                "title": doc["title"],
                "topic": doc.get("topic", "training"),
                "heading": sec["heading"],
                "body": sec["body"],
            })

    if not pool:
        raise ValueError("未从长文档中解析出有效段落，请检查文档内容是否为空")

    n = min(max(1, target_cases), len(pool))
    step = len(pool) / n
    sampled = [pool[int(i * step)] for i in range(n)]

    query_templates = [
        ("concept_caution", "关于「{heading}」，核心概念和训练注意事项分别是什么？"),
        ("cross_section", "在「{heading}」这一部分，具体原理、常见错误和调整建议有哪些？"),
        ("long_tail_term", "请解释训练资料中提到的「{heading}」以及关键术语（{kw}）的含义与应用。"),
    ]

    cases: List[Dict[str, Any]] = []
    for idx, item in enumerate(sampled):
        qtype, tpl = query_templates[idx % len(query_templates)]
        kws = _pick_keywords(item["heading"], item["body"], limit=3)
        query = tpl.format(heading=item["heading"][:40], kw="、".join(kws[:2]) or item["heading"][:20])
        cases.append({
            "case_id": f"LD_{idx + 1:03d}",
            "query": query,
            "topic": item["topic"],
            "query_type": qtype,
            "expected_doc_ids": [item["document_id"]],
            "expected_titles": [item["title"]],
            "expected_chunk_keywords": kws,
            "min_keyword_hits": 1,
            "is_negative": False,
            "notes": f"抽样自《{item['title']}》- {item['heading'][:40]}（待人工抽查微调）",
        })

    return {
        "suite_name": suite_name,
        "version": "1.0.0-draft",
        "description": f"基于 {len(documents)} 篇长文档均匀抽样生成的 {len(cases)} 条长文档检索测试集（支持段落关键词级命中校验）。",
        "cases": cases,
    }
