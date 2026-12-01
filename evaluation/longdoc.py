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
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from core.embeddings import EmbeddingProvider, collection_name_for_embedding
from tooling.chunking import (
    BaselineFixedChunker,
    ChunkItem,
    ChunkingStrategy,
    PARENT_CHILD_SCHEMA_VERSION,
    build_chunking_strategy,
    expand_parent_chunks,
    fetch_parent_siblings_from_collection,
)

logger = logging.getLogger(__name__)

_SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".json", ".pdf", ".docx"}
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_CN_CHAPTER_RE = re.compile(r"^(第[一二三四五六七八九十百千0-9]+[章节篇部讲]|[\d]+(?:\.[\d]+)*\s+\S+)")


def chunk_text_baseline_500(text: str, chunk_size: int = 500) -> List[str]:
    """与 tooling/knowledge_base.py 完全一致的固定 500 字按句号硬切逻辑（Step 2 Before 基线）。"""
    return BaselineFixedChunker(chunk_size=chunk_size).chunk_plain(text)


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

    使用独立的持久化路径与独立 Collection，绝不读写线上 `fitness_knowledge_v1` / `fitness_knowledge_bge_m3_v2`。
    Step 4 支持：
      - `embedding_provider`: `BAAI/bge-m3` (1024 维) vs `local` (384 维) 按维度隔离集合；
      - `chunking_strategy`: `baseline_500` / `sliding_window` / `heading_aware` / `parent_child`。
    """

    BASE_COLLECTION_NAME = "rag_eval_longdoc_v1"

    def __init__(
        self,
        *,
        chroma_path: str | pathlib.Path = "./data/chroma_longdoc",
        collection_name: Optional[str] = None,
        chunker: Optional[Callable[[str], List[str]]] = None,
        chunking_strategy: Optional[Union[str, ChunkingStrategy]] = None,
        embedding_provider: Optional[EmbeddingProvider] = None,
        batch_size: int = 64,
    ):
        self.chroma_path = pathlib.Path(chroma_path)
        self.chroma_path.mkdir(parents=True, exist_ok=True)
        self.embedding_provider = embedding_provider or EmbeddingProvider()
        self._custom_chunker = chunker
        if chunker is None:
            self.chunking_strategy: ChunkingStrategy = (
                chunking_strategy
                if isinstance(chunking_strategy, ChunkingStrategy)
                else build_chunking_strategy(chunking_strategy)
            )
        else:
            self.chunking_strategy = BaselineFixedChunker(chunk_size=500)

        if collection_name:
            self.collection_name = collection_name
        else:
            base = self.BASE_COLLECTION_NAME
            derived = collection_name_for_embedding(
                base,
                provider=self.embedding_provider.provider,
                model=self.embedding_provider.model,
                dimension=self.embedding_provider.dimension,
            )
            strat_name = self.chunking_strategy.name
            self.collection_name = derived if strat_name == "baseline_500" else f"{derived}_{strat_name}"

        self.batch_size = max(1, batch_size)
        import chromadb

        self._client = chromadb.PersistentClient(
            path=str(self.chroma_path),
            settings=chromadb.Settings(anonymized_telemetry=False),
        )
        self._ef = self.embedding_provider.as_chroma_ef()
        col_kwargs: Dict[str, Any] = {
            "name": self.collection_name,
            "metadata": {
                "description": "Step 2/4 长文档独立隔离评测集合",
                "hnsw:space": "cosine",
                "embedding_model": self.embedding_provider.model,
                "embedding_dim": self.embedding_provider.dimension,
                "chunking_strategy": self.chunking_strategy.name,
                **(
                    {"parent_child_schema": PARENT_CHILD_SCHEMA_VERSION}
                    if self.chunking_strategy.name == "parent_child"
                    else {}
                ),
            },
        }
        if self._ef is not None:
            col_kwargs["embedding_function"] = self._ef
        self._collection = self._client.get_or_create_collection(**col_kwargs)

    def reset_collection(self) -> None:
        """清空并重建隔离测试集合（用于更换分片策略重跑实验）。"""
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        col_kwargs: Dict[str, Any] = {
            "name": self.collection_name,
            "metadata": {
                "description": "Step 2/4 长文档独立隔离评测集合",
                "hnsw:space": "cosine",
                "embedding_model": self.embedding_provider.model,
                "embedding_dim": self.embedding_provider.dimension,
                "chunking_strategy": self.chunking_strategy.name,
                **(
                    {"parent_child_schema": PARENT_CHILD_SCHEMA_VERSION}
                    if self.chunking_strategy.name == "parent_child"
                    else {}
                ),
            },
        }
        if self._ef is not None:
            col_kwargs["embedding_function"] = self._ef
        self._collection = self._client.get_or_create_collection(**col_kwargs)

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
            if self._custom_chunker is not None:
                plain_chunks = self._custom_chunker(content)
                chunk_items: List[ChunkItem] = [
                    ChunkItem(content=c, chunk_index=i, total_chunks=len(plain_chunks), strategy="custom")
                    for i, c in enumerate(plain_chunks)
                ]
            else:
                chunk_items = self.chunking_strategy.chunk(content, title=title, document_id=raw_id)

            doc_texts = [ci.content for ci in chunk_items]
            ids = [f"{doc_hash}:{i}" for i in range(len(chunk_items))]
            metadatas = []
            for i, ci in enumerate(chunk_items):
                meta: Dict[str, Any] = {
                    "title": title,
                    "raw_document_id": raw_id,
                    "document_id": doc_hash,
                    "version": version,
                    "chunk_index": i,
                    "total_chunks": len(chunk_items),
                    "topic": topic,
                    "chunk_strategy": ci.strategy,
                }
                if ci.heading_path:
                    meta["heading_path"] = ci.heading_path
                if ci.parent_id:
                    meta["parent_id"] = ci.parent_id
                    meta["child_index"] = int(ci.child_index)
                    meta["prefix_len"] = int(ci.prefix_len)
                    meta["overlap_chars"] = int(ci.overlap_chars)
                if ci.parent_content:
                    meta["parent_content"] = ci.parent_content
                metadatas.append(meta)

            for start in range(0, len(doc_texts), self.batch_size):
                end = start + self.batch_size
                self._collection.upsert(
                    ids=ids[start:end],
                    documents=doc_texts[start:end],
                    metadatas=metadatas[start:end],
                )

            total_chunks += len(doc_texts)
            per_doc_stats.append({
                "document_id": raw_id,
                "title": title,
                "char_count": len(content),
                "chunk_count": len(doc_texts),
                "chunking_strategy": self.chunking_strategy.name,
            })

        return {
            "collection_name": self.collection_name,
            "chroma_path": str(self.chroma_path),
            "embedding_model": self.embedding_provider.model,
            "embedding_dim": self.embedding_provider.dimension,
            "chunking_strategy": self.chunking_strategy.name,
            "document_count": len(per_doc_stats),
            "total_chunks": total_chunks,
            "documents": per_doc_stats,
        }

    def search(self, query: str, top_k: int = 5, topic: Optional[str] = None) -> List[Dict[str, Any]]:
        count = self._collection.count()
        if not count:
            return []
        is_parent_child = self.chunking_strategy.name == "parent_child"
        n_results = min(count, min(20, max(top_k * 3, top_k + 6)) if is_parent_child else min(top_k, count))
        results = self._collection.query(
            query_texts=[query],
            n_results=n_results,
            **({"where": {"topic": topic}} if topic is not None else {}),
        )
        items: List[Dict[str, Any]] = []
        if results["documents"] and results["documents"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                meta = meta or {}
                items.append({
                    "title": meta.get("title", ""),
                    "content": doc,
                    "score": round(1.0 - dist, 4),
                    "chunk": meta.get("chunk_index", 0),
                    "document_id": meta.get("document_id", ""),
                    "raw_document_id": meta.get("raw_document_id", ""),
                    "version": meta.get("version", ""),
                    **({"topic": meta["topic"]} if "topic" in meta else {}),
                    **({"heading_path": meta["heading_path"]} if "heading_path" in meta else {}),
                    **({"parent_id": meta["parent_id"]} if "parent_id" in meta else {}),
                    **({"parent_content": meta["parent_content"]} if "parent_content" in meta else {}),
                    **({"child_index": meta["child_index"]} if "child_index" in meta else {}),
                    **({"prefix_len": meta["prefix_len"]} if "prefix_len" in meta else {}),
                    **({"overlap_chars": meta["overlap_chars"]} if "overlap_chars" in meta else {}),
                    **({"chunk_strategy": meta["chunk_strategy"]} if "chunk_strategy" in meta else {}),
                })
        return expand_parent_chunks(
            items,
            top_k=top_k,
            sibling_fetcher=lambda pids: fetch_parent_siblings_from_collection(self._collection, pids),
        )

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
