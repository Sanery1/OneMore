"""
统一 RAG Embedding 提供器（Step 4 实验 G）。

设计目标：
  1. 与意图识别（core/intent_embedding.py）及 Memory V2（memory/retrieval.py）统一，
     默认优先使用硅基流动免费 `BAAI/bge-m3`（1024 维），告别 ChromaDB 默认英文小模型 `all-MiniLM-L6-v2`（384 维）。
  2. 支持 `RAG_EMBEDDING_PROVIDER=auto|siliconflow|openai|local`、`RAG_EMBEDDING_BASE_URL`、
     `RAG_EMBEDDING_API_KEY`、`RAG_EMBEDDING_MODEL`、`RAG_EMBEDDING_DIM`、`RAG_EMBEDDING_BATCH_SIZE`。
  3. 严格按模型与维度隔离 Chroma Collection 名称（如 `fitness_knowledge_bge_m3_v2` vs `fitness_knowledge_v1`），
     本地向量仅作为离线或远端故障兜底，绝不将 384 维与 1024 维写入同一 Collection。
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import re
import struct
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence

import httpx

logger = logging.getLogger(__name__)

DEFAULT_SILICONFLOW_EMBEDDING_URL = "https://api.siliconflow.cn/v1"
DEFAULT_REMOTE_EMBEDDING_MODEL = "BAAI/bge-m3"
DEFAULT_REMOTE_EMBEDDING_DIM = 1024
DEFAULT_LOCAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_LOCAL_EMBEDDING_DIM = 384


def _env_int(name: str, default: int, *, minimum: int = 1, maximum: int = 4096) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, min(maximum, int(raw)))
    except ValueError:
        return default


def _env_float(name: str, default: float, *, minimum: float = 0.5) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        return default


def _slugify_model(model: str) -> str:
    tail = model.split("/")[-1].strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "_", tail).strip("_")
    return slug or "custom"


def collection_name_for_embedding(
    base_name: str,
    *,
    provider: str,
    model: str,
    dimension: int,
) -> str:
    """
    按 Embedding 模型与维度派生严格隔离的 Chroma Collection 名称。

    - local (all-MiniLM-L6-v2 / 384d): 沿用历史集合名（如 fitness_knowledge_v1 / rag_eval_longdoc_v1）
    - siliconflow / openai (BAAI/bge-m3 / 1024d): 使用显式隔离名（如 fitness_knowledge_bge_m3_v2）
    """
    if provider == "local":
        return base_name
    slug = _slugify_model(model)
    stem = re.sub(r"_v\d+$", "", base_name)
    if slug == "bge_m3" and dimension == 1024:
        return f"{stem}_bge_m3_v2"
    return f"{stem}_{slug}_{dimension}d_v2"


class EmbeddingProvider:
    """
    统一的同步/批处理 RAG Embedding 客户端（基于 httpx，零额外 SDK 依赖）。

    说明：ChromaDB 的 `Collection.upsert()` / `Collection.query()` 均在同步线程中调用
    `embedding_function(texts)`，因此核心批处理接口提供线程安全、带重试与 L2 归一化的同步请求。
    """

    def __init__(
        self,
        *,
        provider: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        dimension: Optional[int] = None,
        batch_size: Optional[int] = None,
        max_input_chars: Optional[int] = None,
        timeout_s: Optional[float] = None,
        max_retries: int = 2,
        cooldown_s: float = 45.0,
        cache_size: int = 0,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        raw_provider = (
            provider
            if provider is not None
            else os.getenv("RAG_EMBEDDING_PROVIDER", "auto")
        ).strip().lower() or "auto"
        if raw_provider not in {"auto", "siliconflow", "openai", "local"}:
            raise ValueError(
                f"不支持的 RAG_EMBEDDING_PROVIDER: {raw_provider!r}，可选值: auto, siliconflow, openai, local"
            )

        resolved_key = (
            api_key
            if api_key is not None
            else (
                os.getenv("RAG_EMBEDDING_API_KEY", "").strip()
                or os.getenv("SILICONFLOW_API_KEY", "").strip()
            )
        )
        raw_base = (
            base_url
            if base_url is not None
            else os.getenv("RAG_EMBEDDING_BASE_URL", "")
        ).strip().rstrip("/")

        if raw_provider == "auto":
            if resolved_key:
                effective_provider = "openai" if raw_base and "siliconflow" not in raw_base else "siliconflow"
            else:
                effective_provider = "local"
        else:
            effective_provider = raw_provider

        if effective_provider != "local" and not resolved_key:
            raise ValueError(
                f"RAG_EMBEDDING_PROVIDER={effective_provider} 需要配置 RAG_EMBEDDING_API_KEY 或 SILICONFLOW_API_KEY"
            )

        self.configured_provider = raw_provider
        self.provider = effective_provider
        self.api_key = resolved_key

        if self.provider == "local":
            self.base_url = ""
            self.endpoint = ""
            self.model = (model or DEFAULT_LOCAL_EMBEDDING_MODEL).strip()
            self.dimension = int(dimension or DEFAULT_LOCAL_EMBEDDING_DIM)
        else:
            self.base_url = raw_base or DEFAULT_SILICONFLOW_EMBEDDING_URL
            self.endpoint = (
                self.base_url
                if self.base_url.endswith("/embeddings")
                else f"{self.base_url}/embeddings"
            )
            self.model = (
                model
                or os.getenv("RAG_EMBEDDING_MODEL", "").strip()
                or DEFAULT_REMOTE_EMBEDDING_MODEL
            )
            self.dimension = int(
                dimension or _env_int("RAG_EMBEDDING_DIM", DEFAULT_REMOTE_EMBEDDING_DIM, minimum=16, maximum=8192)
            )

        self.batch_size = int(
            batch_size or _env_int("RAG_EMBEDDING_BATCH_SIZE", 32, minimum=1, maximum=128)
        )
        self.max_input_chars = int(
            max_input_chars or _env_int("RAG_EMBEDDING_MAX_CHARS", 4000, minimum=128, maximum=32000)
        )
        self.timeout_s = float(timeout_s or _env_float("RAG_EMBEDDING_TIMEOUT_S", 20.0))
        self.max_retries = max(0, int(max_retries))
        self.cooldown_s = max(1.0, float(cooldown_s))

        self._http_client = http_client
        self._owns_client = http_client is None
        self._cache_size = max(0, int(cache_size))
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[str, List[float]] = OrderedDict()
        self.retry_at: float = 0.0
        self.last_error: Optional[str] = None
        self.total_calls: int = 0
        self.total_tokens: int = 0

    @property
    def is_remote(self) -> bool:
        return self.provider != "local"

    @property
    def in_cooldown(self) -> bool:
        return time.monotonic() < self.retry_at

    def status(self) -> Dict[str, Any]:
        return {
            "configured_provider": self.configured_provider,
            "provider": self.provider,
            "model": self.model,
            "dimension": self.dimension,
            "is_remote": self.is_remote,
            "endpoint": self.endpoint or "local://chromadb-default",
            "cooldown": self.in_cooldown,
            "last_error": self.last_error,
            "total_calls": self.total_calls,
            "total_tokens": self.total_tokens,
        }

    def clear_cache(self) -> None:
        """清空本地向量缓存（用于多组消融实验公平对比 P95 延迟）。"""
        with self._cache_lock:
            self._cache.clear()

    def close(self) -> None:
        if self._owns_client and self._http_client is not None:
            try:
                self._http_client.close()
            except Exception:
                pass
            self._http_client = None

    def _get_client(self) -> httpx.Client:
        if self._http_client is None:
            self._http_client = httpx.Client(timeout=self.timeout_s, follow_redirects=False)
            self._owns_client = True
        return self._http_client

    def _prepare_texts(self, texts: Sequence[str]) -> List[str]:
        if not self.is_remote:
            raise RuntimeError("local EmbeddingProvider 交由 ChromaDB 内置模型计算，不调用远端 API")
        items = [str(t or "").strip()[: self.max_input_chars] or " " for t in texts]
        if items and self.in_cooldown:
            raise RuntimeError(f"EmbeddingProvider 处于冷却中（上次错误: {self.last_error}）")
        return items

    def _split_cached(self, items: List[str]) -> tuple[List[Optional[List[float]]], List[int], List[str]]:
        results: List[Optional[List[float]]] = [None] * len(items)
        missing_indices: List[int] = []
        missing_texts: List[str] = []
        if self._cache_size > 0:
            with self._cache_lock:
                for idx, txt in enumerate(items):
                    cached = self._cache.get(txt)
                    if cached is not None:
                        self._cache.move_to_end(txt)
                        results[idx] = list(cached)
                    else:
                        missing_indices.append(idx)
                        missing_texts.append(txt)
        else:
            missing_indices = list(range(len(items)))
            missing_texts = items
        return results, missing_indices, missing_texts

    def _store_fetched(
        self,
        results: List[Optional[List[float]]],
        missing_indices: List[int],
        missing_texts: List[str],
        fetched: List[List[float]],
    ) -> List[List[float]]:
        for idx, txt, vec in zip(missing_indices, missing_texts, fetched):
            results[idx] = vec
            if self._cache_size > 0:
                with self._cache_lock:
                    self._cache[txt] = list(vec)
                    self._cache.move_to_end(txt)
                    while len(self._cache) > self._cache_size:
                        self._cache.popitem(last=False)
        return [v for v in results if v is not None]

    def _build_request(self, batch: Sequence[str]) -> tuple[Dict[str, str], Dict[str, Any]]:
        payload = {
            "model": self.model,
            "input": list(batch),
            "encoding_format": "float",
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        return headers, payload

    def _record_response(self, body: Dict[str, Any], expected_count: int) -> List[List[float]]:
        usage = body.get("usage")
        if isinstance(usage, dict):
            self.total_tokens += int(usage.get("total_tokens") or usage.get("prompt_tokens") or 0)
        self.total_calls += 1
        vectors = self._parse_and_normalize(body, expected_count)
        self.last_error = None
        return vectors

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        """批量生成 L2 归一化向量（同步入口，供 ChromaDB / RAG 检索使用）。"""
        items = self._prepare_texts(texts)
        if not items:
            return []
        results, missing_indices, missing_texts = self._split_cached(items)
        if missing_texts:
            fetched: List[List[float]] = []
            client = self._get_client()
            for start in range(0, len(missing_texts), self.batch_size):
                batch = missing_texts[start : start + self.batch_size]
                fetched.extend(self._request_batch(client, batch))
            return self._store_fetched(results, missing_indices, missing_texts, fetched)
        return [v for v in results if v is not None]

    async def embed_texts_async(
        self,
        texts: Sequence[str],
        *,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> List[List[float]]:
        """批量生成 L2 归一化向量（异步入口，与同步入口共用配置、缓存、重试与冷却）。"""
        items = self._prepare_texts(texts)
        if not items:
            return []
        results, missing_indices, missing_texts = self._split_cached(items)
        if missing_texts:
            fetched: List[List[float]] = []
            if http_client is not None:
                for start in range(0, len(missing_texts), self.batch_size):
                    batch = missing_texts[start : start + self.batch_size]
                    fetched.extend(await self._request_batch_async(http_client, batch))
            else:
                async with httpx.AsyncClient(timeout=self.timeout_s, follow_redirects=False) as client:
                    for start in range(0, len(missing_texts), self.batch_size):
                        batch = missing_texts[start : start + self.batch_size]
                        fetched.extend(await self._request_batch_async(client, batch))
            return self._store_fetched(results, missing_indices, missing_texts, fetched)
        return [v for v in results if v is not None]

    def _request_batch(self, client: httpx.Client, batch: Sequence[str]) -> List[List[float]]:
        headers, payload = self._build_request(batch)
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = client.post(self.endpoint, headers=headers, json=payload, timeout=self.timeout_s)
                if resp.status_code in {408, 429, 500, 502, 503, 504} and attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                return self._record_response(resp.json(), len(batch))
            except (httpx.TimeoutException, httpx.TransportError) as ex:
                last_exc = ex
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
            except httpx.HTTPStatusError as ex:
                code = ex.response.status_code if ex.response is not None else 0
                last_exc = RuntimeError(f"http_{code}")
                break
            except Exception as ex:
                last_exc = ex
                break

        self.last_error = str(last_exc) if last_exc else "embedding_failed"
        self.retry_at = time.monotonic() + self.cooldown_s
        raise RuntimeError(f"Embedding 请求失败 ({self.model}): {self.last_error}") from last_exc

    async def _post_and_parse_async(self, client: httpx.AsyncClient, batch: Sequence[str]) -> List[List[float]]:
        """单次异步请求与严格校验解析（供薄封装客户端复用，不吞原始 HTTPStatusError / ValueError）。"""
        headers, payload = self._build_request(batch)
        resp = await client.post(self.endpoint, headers=headers, json=payload, timeout=self.timeout_s)
        resp.raise_for_status()
        return self._record_response(resp.json(), len(batch))

    async def _request_batch_async(self, client: httpx.AsyncClient, batch: Sequence[str]) -> List[List[float]]:
        headers, payload = self._build_request(batch)
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await client.post(self.endpoint, headers=headers, json=payload, timeout=self.timeout_s)
                if resp.status_code in {408, 429, 500, 502, 503, 504} and attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                return self._record_response(resp.json(), len(batch))
            except asyncio.CancelledError:
                raise
            except (httpx.TimeoutException, httpx.TransportError) as ex:
                last_exc = ex
                if attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
            except httpx.HTTPStatusError as ex:
                code = ex.response.status_code if ex.response is not None else 0
                last_exc = RuntimeError(f"http_{code}")
                break
            except Exception as ex:
                last_exc = ex
                break

        self.last_error = str(last_exc) if last_exc else "embedding_failed"
        self.retry_at = time.monotonic() + self.cooldown_s
        raise RuntimeError(f"Embedding 请求失败 ({self.model}): {self.last_error}") from last_exc

    def _parse_and_normalize(self, body: Dict[str, Any], expected_count: int) -> List[List[float]]:
        rows = body.get("data")
        if not isinstance(rows, list) or len(rows) != expected_count:
            raise ValueError(f"Embedding 返回数量异常: expected={expected_count}, got={len(rows) if isinstance(rows, list) else type(rows).__name__}")

        result: List[Optional[List[float]]] = [None] * expected_count
        dim: Optional[int] = None
        for pos, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError("Embedding 返回行不是对象")
            idx = row.get("index", pos)
            vec = row.get("embedding")
            if type(idx) is not int or not 0 <= idx < expected_count or result[idx] is not None:
                raise ValueError(f"Embedding 索引异常: {idx!r}")
            if not isinstance(vec, list) or not vec:
                raise ValueError("Embedding 向量为空或非列表")
            if any(type(x) not in (int, float) or not math.isfinite(float(x)) for x in vec):
                raise ValueError("Embedding 向量包含非法数值")
            if dim is None:
                dim = len(vec)
            elif len(vec) != dim:
                raise ValueError(f"Embedding 维度不一致: {len(vec)} != {dim}")
            norm = math.sqrt(sum(float(x) * float(x) for x in vec))
            if not math.isfinite(norm) or norm == 0.0:
                raise ValueError("Embedding 向量范数为 0")
            result[idx] = [float(x) / norm for x in vec]

        if dim is not None and dim != self.dimension:
            self.dimension = dim
        return [v for v in result if v is not None]

    def as_chroma_ef(self) -> Optional["ChromaEmbeddingAdapter"]:
        """返回 ChromaDB 1.x 兼容的 EmbeddingFunction；local 模式返回 None 以复用 Chroma 默认模型。"""
        if not self.is_remote:
            return None
        return ChromaEmbeddingAdapter(self)


class ChromaEmbeddingAdapter:
    """ChromaDB 0.5+/1.x EmbeddingFunction 协议适配器（无硬性 chromadb 导入依赖）。"""

    def __init__(self, provider: EmbeddingProvider) -> None:
        self._provider = provider

    def __call__(self, input: Sequence[str]) -> List[List[float]]:
        return self._provider.embed_texts(input)

    def embed_query(self, input: Sequence[str]) -> List[List[float]]:
        return self._provider.embed_texts(input)

    @staticmethod
    def name() -> str:
        return "echomind_rag_embedding"

    def get_config(self) -> Dict[str, Any]:
        return {
            "provider": self._provider.provider,
            "model": self._provider.model,
            "dimension": self._provider.dimension,
            "base_url": self._provider.base_url,
        }

    @staticmethod
    def build_from_config(config: Dict[str, Any]) -> "ChromaEmbeddingAdapter":
        provider = EmbeddingProvider(
            provider=config.get("provider", "auto"),
            model=config.get("model"),
            dimension=config.get("dimension"),
            base_url=config.get("base_url"),
        )
        return ChromaEmbeddingAdapter(provider)

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> List[str]:
        return ["cosine", "l2", "ip"]

    def validate_config_update(self, old_config: Dict[str, Any], new_config: Dict[str, Any]) -> None:
        old_dim = old_config.get("dimension")
        new_dim = new_config.get("dimension")
        if old_dim and new_dim and int(old_dim) != int(new_dim):
            raise ValueError(f"禁止在同一 Collection 上切换 Embedding 维度: {old_dim} -> {new_dim}")

    def is_legacy(self) -> bool:
        return False


class StubEmbeddingProvider:
    """确定性离线 Embedding Stub：同步与异步入口对同一文本返回完全一致的单位向量。"""

    def __init__(self, *, dimension: int = DEFAULT_REMOTE_EMBEDDING_DIM, model: str = "stub-embedding") -> None:
        if int(dimension) < 1:
            raise ValueError("dimension 必须 >= 1")
        self.configured_provider = "stub"
        self.provider = "stub"
        self.model = model
        self.dimension = int(dimension)
        self.base_url = "stub://local"
        self.endpoint = "stub://local/embeddings"
        self.last_error: Optional[str] = None
        self.retry_at: float = 0.0
        self.total_calls: int = 0
        self.total_tokens: int = 0

    @property
    def is_remote(self) -> bool:
        return True

    @property
    def in_cooldown(self) -> bool:
        return False

    def status(self) -> Dict[str, Any]:
        return {
            "configured_provider": self.configured_provider,
            "provider": self.provider,
            "model": self.model,
            "dimension": self.dimension,
            "is_remote": True,
            "endpoint": self.endpoint,
            "cooldown": False,
            "last_error": None,
            "total_calls": self.total_calls,
            "total_tokens": self.total_tokens,
        }

    def _embed_one(self, text: str) -> List[float]:
        seed = (str(text or "").strip() or " ").encode("utf-8")
        raw: List[float] = []
        counter = 0
        while len(raw) < self.dimension:
            digest = hashlib.sha256(seed + b":" + str(counter).encode("ascii")).digest()
            counter += 1
            for offset in range(0, len(digest), 4):
                if len(raw) >= self.dimension:
                    break
                val = struct.unpack(">I", digest[offset : offset + 4])[0]
                raw.append((val / 0xFFFFFFFF) * 2.0 - 1.0)
        norm = math.sqrt(sum(x * x for x in raw)) or 1.0
        return [x / norm for x in raw]

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        items = list(texts)
        if not items:
            return []
        self.total_calls += 1
        return [self._embed_one(t) for t in items]

    async def embed_texts_async(
        self,
        texts: Sequence[str],
        *,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> List[List[float]]:
        return self.embed_texts(texts)

    def as_chroma_ef(self) -> ChromaEmbeddingAdapter:
        return ChromaEmbeddingAdapter(self)  # type: ignore[arg-type]
