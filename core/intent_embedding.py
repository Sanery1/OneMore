"""意图匹配向量薄封装：委托 core.embeddings.EmbeddingProvider，保证模板与查询同向量空间。"""
import asyncio
import hashlib
import json
import os
import time
from typing import Any, Optional

import httpx

from core.embeddings import (
    DEFAULT_REMOTE_EMBEDDING_MODEL,
    DEFAULT_SILICONFLOW_EMBEDDING_URL,
    EmbeddingProvider,
)


class IntentEmbedding:
    MODEL = DEFAULT_REMOTE_EMBEDDING_MODEL

    def __init__(self, *, embedding_provider: Optional[Any] = None):
        self.key = os.getenv("SILICONFLOW_API_KEY", "").strip()
        self.provider = os.getenv("INTENT_EMBEDDING_PROVIDER", "auto").strip().lower()
        if self.provider not in {"auto", "local", "siliconflow"}:
            raise ValueError("INTENT_EMBEDDING_PROVIDER 只支持 auto/local/siliconflow")
        if embedding_provider is not None:
            self._embedder = embedding_provider
            self.enabled = bool(getattr(embedding_provider, "is_remote", True))
        else:
            self.enabled = self.provider != "local" and bool(self.key)
            if self.enabled:
                self._embedder = EmbeddingProvider(
                    provider="siliconflow",
                    api_key=self.key,
                    model=self.MODEL,
                    timeout_s=6.0,
                    max_retries=0,
                    cooldown_s=60.0,
                )
            else:
                self._embedder = EmbeddingProvider(provider="local")
        self.retry_at = 0.0
        self.last_error = None
        self.remote_templates = {}
        self.local_templates = {}
        self.lock = asyncio.Lock()

    @property
    def URL(self) -> str:
        return self._embedder.endpoint or f"{DEFAULT_SILICONFLOW_EMBEDDING_URL}/embeddings"

    def status(self):
        return {
            "configured_provider": self.provider,
            "online_configured": self.enabled,
            "model": self._embedder.model if self.enabled else "local-ngram-256",
            "cooldown": time.monotonic() < self.retry_at,
            "last_error": self.last_error,
        }

    async def vectors(self, message, templates, local_embed):
        # 快照防止 learn 在远程请求期间改变模板顺序或数量。
        snapshot = {key: tuple(texts) for key, texts in templates.items()}
        fingerprint = hashlib.sha256(
            json.dumps([(str(k), v) for k, v in snapshot.items()], ensure_ascii=True).encode()
        ).hexdigest()
        if self.enabled and time.monotonic() >= self.retry_at:
            try:
                async with asyncio.timeout(8):
                    async with httpx.AsyncClient(timeout=6, follow_redirects=False) as client:
                        async with self.lock:
                            if time.monotonic() < self.retry_at:
                                raise RuntimeError("cooldown")
                            if fingerprint not in self.remote_templates:
                                texts = [text for group in snapshot.values() for text in group]
                                vectors = []
                                for start in range(0, len(texts), 32):
                                    vectors.extend(await self._request(client, texts[start : start + 32]))
                                if len({len(v) for v in vectors}) != 1:
                                    raise ValueError("template_dimension_mismatch")
                                groups, offset = {}, 0
                                for key, group in snapshot.items():
                                    groups[key] = vectors[offset : offset + len(group)]
                                    offset += len(group)
                                self.remote_templates = {fingerprint: groups}
                            groups = self.remote_templates[fingerprint]
                        query = (await self._request(client, [message]))[0]
                        if any(len(v) != len(query) for group in groups.values() for v in group):
                            self.remote_templates.clear()
                            raise ValueError("query_dimension_mismatch")
                        self.last_error = None
                        return groups, query, f"{self._embedder.provider}/{self._embedder.model}"
            except asyncio.CancelledError:
                raise
            except Exception as ex:
                # 不记录异常全文，避免暴露请求内容或认证信息。
                self.last_error = (
                    f"http_{ex.response.status_code}"
                    if isinstance(ex, httpx.HTTPStatusError)
                    else type(ex).__name__
                )
                self.retry_at = time.monotonic() + 60
        if fingerprint not in self.local_templates:
            self.local_templates = {
                fingerprint: {key: [local_embed(t) for t in group] for key, group in snapshot.items()}
            }
        return self.local_templates[fingerprint], local_embed(message), "local-ngram"

    async def _request(self, client, texts):
        if hasattr(self._embedder, "_post_and_parse_async"):
            return await self._embedder._post_and_parse_async(client, texts)
        return await self._embedder.embed_texts_async(texts, http_client=client)
