"""
RAG 知识库 —— 基于 ChromaDB 的真实检索实现。

功能：
  1. 文档导入：将文本切片后存入 ChromaDB（自动生成 Embedding）
  2. 语义检索：根据 query 从知识库中检索最相关的文档片段
  3. 与 MCP 工具框架集成：作为 knowledge_search 工具的真实 handler

ChromaDB 在这里的角色：
  - memory/ 中用于存储对话记忆（情景记忆 + 用户画像）
  - 这里用于存储知识库文档（RAG 检索）
  两者是不同的 collection，互不干扰。
"""
import asyncio
import hashlib
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import chromadb

from core.embeddings import (
    EmbeddingProvider,
    collection_name_for_embedding,
)
from tooling.chunking import (
    BaselineFixedChunker,
    ChunkingStrategy,
    PARENT_CHILD_SCHEMA_VERSION,
    build_chunking_strategy,
    expand_parent_chunks,
    fetch_parent_siblings_from_collection,
)

logger = logging.getLogger(__name__)


class KnowledgeBase:
    """
    基于 ChromaDB 的 RAG 知识库。

    Step 4 重构特性：
      1. 统一 EmbeddingProvider：默认优先使用免费 `BAAI/bge-m3`（1024 维，cosine 空间），
         本地 `all-MiniLM-L6-v2`（384 维）退居离线/远端故障兜底；
      2. Collection 按 Embedding 模型与维度严格隔离（`fitness_knowledge_bge_m3_v2` vs `fitness_knowledge_v1`），
         杜绝 1024 维与 384 维写入同一集合；
      3. 可插拔分片策略 `ChunkingStrategy`（baseline_500 / sliding_window / heading_aware / parent_child），
         支持 Small-to-Big 父子分块自动回填。
    """

    COLLECTION_NAME = "fitness_knowledge_v1"
    TOPICS = {"general", "training", "nutrition"}

    def __init__(
        self,
        chroma_host: str = "localhost",
        chroma_port: int = 8000,
        chroma_path: str = "./data/chroma",
        *,
        embedding_provider: Optional[EmbeddingProvider] = None,
        chunking_strategy: Optional[Union[str, ChunkingStrategy]] = None,
        collection_name: Optional[str] = None,
    ):
        self._write_lock = threading.RLock()
        self._use_server = False
        self._embedding_provider = embedding_provider or EmbeddingProvider()
        self._chunking: ChunkingStrategy = (
            chunking_strategy
            if isinstance(chunking_strategy, ChunkingStrategy)
            else build_chunking_strategy(chunking_strategy)
        )
        self._collection_name = collection_name or collection_name_for_embedding(
            self.COLLECTION_NAME,
            provider=self._embedding_provider.provider,
            model=self._embedding_provider.model,
            dimension=self._embedding_provider.dimension,
        )
        self._fallback_collection_name = self.COLLECTION_NAME
        self._fallback_collection = None

        try:
            # HttpClient 默认也会初始化 ChromaDB telemetry；显式关闭避免 posthog 兼容性错误日志。
            self._client = chromadb.HttpClient(
                host=chroma_host,
                port=chroma_port,
                settings=chromadb.Settings(anonymized_telemetry=False),
            )
            self._client.heartbeat()
            self._use_server = True
            logger.info(f"知识库 ChromaDB 已连接: {chroma_host}:{chroma_port}")
        except Exception as ex:
            if os.getenv("ECHOMIND_ENV", "development").lower() == "production":
                raise RuntimeError("生产环境知识库 ChromaDB 不可用，禁止切换到本地库") from ex
            logger.info(f"知识库 ChromaDB 服务不可用，使用本地模式: {chroma_path}")
            self._client = chromadb.PersistentClient(
                path=chroma_path,
                settings=chromadb.Settings(anonymized_telemetry=False),
            )

        self._ef = self._embedding_provider.as_chroma_ef()
        col_meta = {
            "description": "FitQNA 健身知识库",
            "hnsw:space": "cosine",
            "embedding_model": self._embedding_provider.model,
            "embedding_dim": self._embedding_provider.dimension,
            "chunking_strategy": self._chunking.name,
            **(
                {"parent_child_schema": PARENT_CHILD_SCHEMA_VERSION}
                if self._chunking.name == "parent_child"
                else {}
            ),
        }
        try:
            self._collection = self._get_or_create_collection(
                self._collection_name,
                embedding_function=self._ef,
                metadata=col_meta,
            )
        except Exception as ex:
            if self._embedding_provider.configured_provider == "auto" and self._embedding_provider.is_remote:
                logger.warning("远端 Embedding 初始化集合失败，回退本地隔离集合 (%s): %s", self.COLLECTION_NAME, ex)
                self._embedding_provider = EmbeddingProvider(provider="local")
                self._ef = None
                self._collection_name = self.COLLECTION_NAME
                self._collection = self._get_or_create_collection(
                    self._collection_name,
                    embedding_function=None,
                    metadata={"description": "FitQNA 健身知识库", "hnsw:space": "cosine"},
                )
            else:
                raise

        # 如果知识库为空，导入默认文档
        seed_demo = os.getenv("ECHOMIND_SEED_DEMO_DOCS", "true").lower() in {"1", "true", "yes"}
        if os.getenv("ECHOMIND_ENV", "development").lower() != "production" and seed_demo and self._collection.count() == 0:
            try:
                self._load_default_docs()
            except Exception as ex:
                if self._embedding_provider.configured_provider == "auto" and self._embedding_provider.is_remote:
                    logger.warning("远端 Embedding 导入示例知识失败，降级使用本地隔离集合: %s", ex)
                    self._embedding_provider = EmbeddingProvider(provider="local")
                    self._ef = None
                    self._collection_name = self.COLLECTION_NAME
                    self._collection = self._get_or_create_collection(
                        self._collection_name,
                        embedding_function=None,
                        metadata={"description": "FitQNA 健身知识库", "hnsw:space": "cosine"},
                    )
                    if self._collection.count() == 0:
                        self._load_default_docs()
                else:
                    raise

    def _get_or_create_collection(self, name: str, *, embedding_function: Any, metadata: Dict[str, Any]):
        kwargs: Dict[str, Any] = {"name": name, "metadata": metadata}
        if embedding_function is not None:
            kwargs["embedding_function"] = embedding_function
        return self._client.get_or_create_collection(**kwargs)

    def _get_local_fallback_collection(self):
        if self._fallback_collection is not None:
            return self._fallback_collection
        if not hasattr(self, "_client"):
            return None
        col = self._get_or_create_collection(
            self._fallback_collection_name,
            embedding_function=None,
            metadata={"description": "FitQNA 健身知识库（本地兜底集合）", "hnsw:space": "cosine"},
        )
        seed_demo = os.getenv("ECHOMIND_SEED_DEMO_DOCS", "true").lower() in {"1", "true", "yes"}
        if os.getenv("ECHOMIND_ENV", "development").lower() != "production" and seed_demo and col.count() == 0:
            path = Path(__file__).resolve().parents[1] / "knowledge" / "fitness_knowledge.json"
            documents = json.loads(path.read_text(encoding="utf-8"))["documents"]
            self._upsert_to_collection(col, documents, strategy=BaselineFixedChunker(chunk_size=500))
        self._fallback_collection = col
        return col

    def embedding_status(self) -> Dict[str, Any]:
        provider = getattr(self, "_embedding_provider", None)
        chunker = getattr(self, "_chunking", None)
        return {
            **(provider.status() if provider is not None else {"provider": "local", "model": "all-MiniLM-L6-v2", "dimension": 384}),
            "collection_name": getattr(self, "_collection_name", self.COLLECTION_NAME),
            "chunking_strategy": chunker.name if chunker is not None else "baseline_500",
        }

    # ── 文档管理 ──────────────────────────────────────────────────────────────

    def _prepare_documents(self, documents: List[Dict[str, str]]) -> Dict[str, tuple]:
        # 相同文档身份在同一批次只采用最后一个版本，避免重复 ID。
        prepared = {}
        for doc in documents:
            title, content = doc.get("title", ""), doc.get("content", "")
            if not isinstance(title, str) or not isinstance(content, str):
                raise ValueError("文档 title 和 content 必须是字符串")
            if not title.strip() or not content.strip():
                raise ValueError("文档标题和内容不能为空")
            explicit_id = doc.get("document_id")
            if explicit_id is not None and (not isinstance(explicit_id, str) or not explicit_id.strip()):
                raise ValueError("document_id 必须是非空字符串")
            identity = json.dumps(["explicit", explicit_id] if explicit_id else ["title", title], ensure_ascii=True)
            if not isinstance(identity, str):
                raise ValueError("document_id 必须是字符串")
            topic = doc.get("topic")
            if topic is not None and (not isinstance(topic, str) or topic not in self.TOPICS):
                raise ValueError("topic 必须是 general、training 或 nutrition")
            prepared[identity] = (title, content, bool(doc.get("document_id")), topic)
        return prepared

    def _upsert_to_collection(
        self,
        collection: Any,
        documents: List[Dict[str, str]],
        *,
        strategy: Optional[ChunkingStrategy] = None,
    ) -> int:
        prepared = self._prepare_documents(documents)
        chunker = strategy or getattr(self, "_chunking", None)
        use_legacy_method = chunker is None or isinstance(chunker, BaselineFixedChunker)
        count = 0
        with self._write_lock:
            for identity, (title, content, explicit, topic) in prepared.items():
                document_id = hashlib.sha256(identity.encode()).hexdigest()
                if use_legacy_method:
                    raw_chunks = self._chunk_text(content, chunk_size=500)
                    chunk_items = None
                    doc_texts = raw_chunks
                else:
                    chunk_items = chunker.chunk(content, title=title, document_id=document_id)
                    doc_texts = [ci.content for ci in chunk_items]

                version = hashlib.sha256(content.encode()).hexdigest()
                ids = [f"{document_id}:{i}" for i in range(len(doc_texts))]
                existing = collection.get(where={"document_id": document_id}, include=["metadatas"])
                old_ids = set(existing["ids"])
                # 仅迁移归属可验证的旧身份；旧显式 ID 与 title: 前缀冲突时保留旧记录供核验。
                _, value = json.loads(identity)
                legacy_identity = value if explicit else f"title:{title}"
                if not explicit or not value.startswith("title:"):
                    legacy_id = hashlib.sha256(legacy_identity.encode()).hexdigest()
                    previous = collection.get(where={"document_id": legacy_id}, include=["metadatas"])
                    old_ids.update(i for i, meta in zip(previous["ids"], previous["metadatas"])
                                   if (meta or {}).get("title") == title)
                if not explicit:
                    # 兼容旧版只有 title/chunk_index 元数据的片段。
                    legacy = collection.get(where={"title": title}, include=["metadatas"])
                    old_ids.update(i for i, meta in zip(legacy["ids"], legacy["metadatas"])
                                   if not (meta or {}).get("document_id"))

                metadatas = []
                for i in range(len(doc_texts)):
                    meta: Dict[str, Any] = {
                        "title": title,
                        "document_id": document_id,
                        "version": version,
                        "chunk_index": i,
                        "total_chunks": len(doc_texts),
                    }
                    if topic is not None:
                        meta["topic"] = topic
                    if chunk_items is not None:
                        ci = chunk_items[i]
                        meta["chunk_strategy"] = ci.strategy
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

                collection.upsert(ids=ids, documents=doc_texts, metadatas=metadatas)
                stale = old_ids - set(ids)
                if stale:
                    collection.delete(ids=list(stale))
                count += len(doc_texts)
        return count

    def add_documents(self, documents: List[Dict[str, str]]) -> int:
        """
        批量导入文档到知识库。

        documents 格式: [{"title": "...", "content": "..."}, ...]
        """
        count = self._upsert_to_collection(self._collection, documents)
        logger.info("知识库写入 %s 个文档片段", count)
        return count

    async def add_documents_async(self, documents: List[Dict[str, str]]) -> int:
        """异步导入文档；ChromaDB 客户端为同步实现，因此放入线程池执行。"""
        return await asyncio.to_thread(self.add_documents, documents)

    def _query_collection(self, collection: Any, query: str, top_k: int, topic: Optional[str]) -> List[Dict[str, Any]]:
        count = collection.count()
        if not count:
            return []
        chunker = getattr(self, "_chunking", None)
        is_parent_child = getattr(chunker, "name", "") == "parent_child"
        n_results = min(count, min(20, max(top_k * 3, top_k + 6)) if is_parent_child else min(top_k, count))
        results = collection.query(
            query_texts=[query],
            n_results=n_results,
            **({"where": {"topic": topic}} if topic is not None else {}),
        )

        items = []
        if results["documents"] and results["documents"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                meta = meta or {}
                item: Dict[str, Any] = {
                    "title":    meta.get("title", ""),
                    "content":  doc,
                    "score":    round(1.0 - dist, 4),  # ChromaDB 返回距离，转为相似度
                    "chunk":    meta.get("chunk_index", 0),
                    "document_id": meta.get("document_id", ""),
                    "version": meta.get("version", ""),
                    **({"topic": meta["topic"]} if "topic" in meta else {}),
                    **({"heading_path": meta["heading_path"]} if "heading_path" in meta else {}),
                    **({"parent_id": meta["parent_id"]} if "parent_id" in meta else {}),
                    **({"parent_content": meta["parent_content"]} if "parent_content" in meta else {}),
                    **({"child_index": meta["child_index"]} if "child_index" in meta else {}),
                    **({"prefix_len": meta["prefix_len"]} if "prefix_len" in meta else {}),
                    **({"overlap_chars": meta["overlap_chars"]} if "overlap_chars" in meta else {}),
                    **({"chunk_strategy": meta["chunk_strategy"]} if "chunk_strategy" in meta else {}),
                }
                items.append(item)
        return expand_parent_chunks(
            items,
            top_k=top_k,
            sibling_fetcher=lambda pids: fetch_parent_siblings_from_collection(collection, pids),
        )

    def search(self, query: str, top_k: int = 5, topic: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        语义检索：根据 query 返回最相关的文档片段。

        若当前使用远端 Embedding（如 BGE-M3）且远端临时不可用，自动切换至独立本地 384 维兜底集合，
        绝不在同一 Collection 内混用不同维度向量。
        """
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise ValueError("top_k 必须是 1–20 的整数")
        if topic is not None and (not isinstance(topic, str) or topic not in self.TOPICS):
            raise ValueError("topic 必须是 general、training 或 nutrition")
        try:
            return self._query_collection(self._collection, query, top_k, topic)
        except Exception as ex:
            provider = getattr(self, "_embedding_provider", None)
            if provider is not None and provider.is_remote and provider.configured_provider == "auto":
                logger.warning("远端 Embedding 检索异常，切换本地隔离兜底集合 (%s): %s", self._fallback_collection_name, ex)
                fallback_col = self._get_local_fallback_collection()
                if fallback_col is not None:
                    return self._query_collection(fallback_col, query, top_k, topic)
            raise

    async def search_async(self, query: str, top_k: int = 5, topic: Optional[str] = None) -> List[Dict[str, Any]]:
        """异步检索；ChromaDB 客户端为同步实现，因此放入线程池执行。"""
        return await asyncio.to_thread(self.search, query, top_k, **({"topic": topic} if topic is not None else {}))

    @property
    def doc_count(self) -> int:
        return self._collection.count()

    async def doc_count_async(self) -> int:
        """异步获取文档片段数量。"""
        return await asyncio.to_thread(self._collection.count)

    # ── MCP 工具 handler ─────────────────────────────────────────────────────

    async def search_handler(self, params: Dict[str, Any], context: Any) -> List[Dict]:
        """
        作为 MCP 工具的 handler 注册。

        MCPToolManager.register(Tool(
            name="knowledge_search",
            handler=kb.search_handler,
            ...
        ))
        """
        query = params.get("query", "")
        top_k = params.get("top_k", 5)
        return await self.search_async(query, top_k=top_k, **({"topic": params["topic"]} if "topic" in params else {}))

    # ── 内部方法 ──────────────────────────────────────────────────────────────

    def _chunk_text(self, text: str, chunk_size: int = 500) -> List[str]:
        """将长文本按 chunk_size 切片，保留语义完整性（按句号/换行切分）。"""
        if len(text) <= chunk_size:
            return [text] if text.strip() else []

        chunks = []
        current = ""
        # 按句子切分
        sentences = text.replace("\n", "。").split("。")
        sentences = [sent[i:i + chunk_size] for sent in sentences
                     for i in range(0, len(sent), chunk_size)]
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

    def _load_default_docs(self) -> None:
        """沿用开发环境空库种子开关；生产环境不自动导入。"""
        path = Path(__file__).resolve().parents[1] / "knowledge" / "fitness_knowledge.json"
        documents = json.loads(path.read_text(encoding="utf-8"))["documents"]
        self.add_documents(documents)
        logger.info("已导入健身知识示例: %s 篇文档", len(documents))
