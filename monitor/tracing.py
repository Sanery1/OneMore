"""
统一可观测性 Trace 底座（Step 1）

设计原则：
  1. 零第三方新依赖，全部基于 Python 标准库实现。
  2. 业务数据原样完整落盘（用户提问、改写子查询、召回文档全文、健身计算参数与结果、
     工具入参/出参、模型回复均不截断、不脱敏），仅对意外混入的凭据密钥（sk- / Bearer /
     api_key / password 等）做安全底线遮蔽。
  3. Trace 级文档内容池（documents）：同一请求中重复出现的召回文档全文仅原样存 1 份，
     各 Span 仅保存轻量引用（doc_ref）与元信息，避免长文档场景下日志体积成倍膨胀。
  4. 并发与线程安全：
     - ContextVar(_current_trace) 隔离多用户并发请求
     - ContextVar(_current_span_id) 隔离单请求内 asyncio.gather 并行协程的父子 Span 链
     - Span 与 RequestTrace 内部加锁，保护 asyncio.to_thread 跨线程并发读写
     - TraceStore 写盘加锁 + 支持异步线程池写入 + 文件尾部倒序读取（避免全量扫盘）
"""
from __future__ import annotations

import asyncio
import copy
import contextvars
import hashlib
import json
import os
import pathlib
import re
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Deque, Dict, Iterator, List, Optional, Tuple, Union


# ── ContextVar 并发上下文隔离 ──────────────────────────────────────────────────

_current_trace: contextvars.ContextVar[Optional["RequestTrace"]] = contextvars.ContextVar(
    "echomind_current_trace", default=None
)
_current_span_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "echomind_current_span_id", default=None
)

_CREDENTIAL_KEY_RE = re.compile(
    r"(?:^|[_\-\s])(password|passwd|secret|api[_\-]?key|authorization|access[_\-]?token|refresh[_\-]?token|private[_\-]?key)(?:$|[_\-\s])|密码",
    re.IGNORECASE,
)
_SK_TOKEN_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b")
_BEARER_TOKEN_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{8,}=*")


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


def _mask_secret_text(text: str) -> str:
    """仅遮蔽意外混入文本中的 API Key / Bearer 令牌，保留全部业务原文。"""
    if "sk-" not in text and "bearer" not in text.lower():
        return text
    masked = _SK_TOKEN_RE.sub("[REDACTED]", text)
    return _BEARER_TOKEN_RE.sub("Bearer [REDACTED]", masked)


def _json_safe(value: Any, *, _mask_credentials: bool = True) -> Any:
    """将任意对象转换为可 JSON 序列化的结构，不做业务截断，仅做密钥底线遮蔽。"""
    if value is None or isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, str):
        return _mask_secret_text(value) if _mask_credentials else value
    if isinstance(value, Enum):
        return _json_safe(value.value, _mask_credentials=_mask_credentials)
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, bytes):
        decoded = value.decode("utf-8", errors="replace")
        return _mask_secret_text(decoded) if _mask_credentials else decoded
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if _mask_credentials and _CREDENTIAL_KEY_RE.search(key_str):
                out[key_str] = "[REDACTED]"
            else:
                out[key_str] = _json_safe(v, _mask_credentials=_mask_credentials)
        return out
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item, _mask_credentials=_mask_credentials) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return _json_safe(asdict(value), _mask_credentials=_mask_credentials)
    if hasattr(value, "model_dump") and callable(value.model_dump):
        try:
            return _json_safe(value.model_dump(), _mask_credentials=_mask_credentials)
        except Exception:
            pass
    if hasattr(value, "to_dict") and callable(value.to_dict):
        try:
            return _json_safe(value.to_dict(), _mask_credentials=_mask_credentials)
        except Exception:
            pass
    text = str(value)
    return _mask_secret_text(text) if _mask_credentials else text


def extract_usage_tokens(resp: Any) -> Tuple[int, int]:
    """安全提取 LLM 响应中的 (input_tokens, output_tokens)，同时兼容 Anthropic 与 OpenAI 协议。"""
    if resp is None:
        return 0, 0
    usage = resp.get("usage") if isinstance(resp, dict) else getattr(resp, "usage", None)
    if usage is None:
        return 0, 0
    if isinstance(usage, dict):
        in_tok = usage.get("input_tokens")
        if in_tok is None:
            in_tok = usage.get("prompt_tokens", 0)
        out_tok = usage.get("output_tokens")
        if out_tok is None:
            out_tok = usage.get("completion_tokens", 0)
    else:
        in_tok = getattr(usage, "input_tokens", None)
        if in_tok is None:
            in_tok = getattr(usage, "prompt_tokens", 0)
        out_tok = getattr(usage, "output_tokens", None)
        if out_tok is None:
            out_tok = getattr(usage, "completion_tokens", 0)
    try:
        return max(0, int(in_tok or 0)), max(0, int(out_tok or 0))
    except (TypeError, ValueError):
        return 0, 0


# ── 文档池去重与还原工具 ──────────────────────────────────────────────────────

def _doc_ref_key(content: str) -> str:
    digest = hashlib.sha256(content.encode("utf-8", errors="ignore")).hexdigest()[:16]
    return f"doc_{digest}"


def intern_doc_in_current_trace(doc: Any) -> Any:
    """若当前存在活跃 RequestTrace，将文档全文存入文档池并返回轻量引用项。"""
    trace = _current_trace.get()
    if trace is None:
        return _json_safe(doc)
    return trace.intern_doc(doc)


def intern_docs_in_current_trace(docs: Any) -> Any:
    """批量将文档列表中的全文存入当前 Trace 文档池。"""
    trace = _current_trace.get()
    if trace is None:
        return _json_safe(docs)
    return trace.intern_docs(docs)


def hydrate_doc(doc: Any, documents: Optional[Dict[str, str]]) -> Any:
    """将含 doc_ref 的轻量文档卡片还原为带完整 content 的字典（供评测与展示读取）。"""
    if not isinstance(doc, dict):
        return doc
    if "content" in doc and doc["content"]:
        return dict(doc)
    ref = doc.get("doc_ref")
    if ref and documents and ref in documents:
        out = dict(doc)
        out["content"] = documents[ref]
        return out
    return dict(doc)


def hydrate_docs(docs: Any, documents: Optional[Dict[str, str]]) -> List[Any]:
    if not isinstance(docs, list):
        return []
    return [hydrate_doc(item, documents) for item in docs]


def extract_retrieval_docs(trace_dict: Dict[str, Any], *, stage: str = "final") -> List[Dict[str, Any]]:
    """
    从序列化后的 Trace 字典中提取指定阶段的完整文档列表（已自动还原全文）。

    stage:
      - "final": 重排/检索后最终返回给 Agent 的文档（供 Step 3 Judge 忠实度评估）
      - "before_rerank": 合并去重后、重排前的全部候选文档（供 Step 2 评估改写召回）
      - "raw_vector": 首个原始查询的裸向量召回文档（供 Step 2 对比裸向量基线）
    """
    documents = trace_dict.get("documents") or {}
    spans = trace_dict.get("spans") or []
    results: List[Dict[str, Any]] = []

    if stage == "raw_vector":
        seen_parents = set()
        for sp in spans:
            if sp.get("kind") == "vector_recall":
                pid = sp.get("parent_id")
                if pid in seen_parents:
                    continue
                seen_parents.add(pid)
                attrs = sp.get("attributes") or {}
                results.extend(hydrate_docs(attrs.get("results") or [], documents))
        return results

    attr_key = "final_results" if stage == "final" else "candidates_before_rerank"
    for sp in spans:
        if sp.get("kind") == "retrieval":
            attrs = sp.get("attributes") or {}
            results.extend(hydrate_docs(attrs.get(attr_key) or [], documents))
    return results


# ── 核心数据结构 ──────────────────────────────────────────────────────────────

@dataclass
class Span:
    """一次请求链路中的单个可观测节点（线程安全）。"""

    span_id: str
    parent_id: Optional[str]
    name: str
    kind: str = "internal"
    start_time_ms: float = 0.0
    end_time_ms: float = 0.0
    duration_ms: float = 0.0
    started_at: str = field(default_factory=_now_iso)
    ended_at: str = ""
    status: str = "ok"
    error: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    model: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)

    _seq: int = field(default=0, repr=False, compare=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def set_attribute(self, key: str, value: Any) -> None:
        safe_val = _json_safe(value)
        with self._lock:
            self.attributes[key] = safe_val

    def update_attributes(self, attrs: Dict[str, Any]) -> None:
        safe_map = {str(k): _json_safe(v) for k, v in attrs.items()}
        with self._lock:
            self.attributes.update(safe_map)

    def set_tokens(
        self,
        input_tokens: int = 0,
        output_tokens: int = 0,
        model: Optional[str] = None,
    ) -> None:
        in_val = max(0, int(input_tokens or 0))
        out_val = max(0, int(output_tokens or 0))
        with self._lock:
            self.input_tokens = in_val
            self.output_tokens = out_val
            if model:
                self.model = model

    def set_usage_from_response(self, resp: Any, model: Optional[str] = None) -> Tuple[int, int]:
        in_tok, out_tok = extract_usage_tokens(resp)
        self.set_tokens(in_tok, out_tok, model=model or self.model)
        return in_tok, out_tok

    def set_error(self, error: Any) -> None:
        msg = _mask_secret_text(str(error))
        with self._lock:
            self.status = "error"
            self.error = msg

    def finish(self, end_time_ms: float, duration_ms: float) -> None:
        ended_at = _now_iso()
        with self._lock:
            self.end_time_ms = end_time_ms
            self.duration_ms = duration_ms
            self.ended_at = ended_at

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            attrs_copy = copy.deepcopy(self.attributes)
            return {
                "span_id": self.span_id,
                "parent_id": self.parent_id,
                "name": self.name,
                "kind": self.kind,
                "start_time_ms": round(self.start_time_ms, 2),
                "end_time_ms": round(self.end_time_ms, 2),
                "duration_ms": round(self.duration_ms, 2),
                "started_at": self.started_at,
                "ended_at": self.ended_at,
                "status": self.status,
                "error": self.error,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.input_tokens + self.output_tokens,
                "model": self.model,
                "attributes": _json_safe(attrs_copy),
            }


@dataclass
class RequestTrace:
    """单次请求的完整端到端 Trace，支持多线程安全追加 Span 与文档池去重。"""

    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = ""
    conv_id: str = ""
    query: str = ""
    response: str = ""
    intent: Optional[str] = None
    intent_group: Optional[str] = None
    primary_agent: Optional[str] = None
    supporting_agents: List[str] = field(default_factory=list)
    agent_types: List[str] = field(default_factory=list)
    tools_used: List[str] = field(default_factory=list)
    routing_reason: str = ""
    routing_confidence: float = 0.0
    escalated: bool = False
    status: str = "success"
    error_code: Optional[str] = None
    started_at: str = field(default_factory=_now_iso)
    ended_at: str = ""
    total_latency_ms: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    llm_call_count: int = 0
    tool_call_count: int = 0
    tool_success_count: int = 0
    retrieval_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    documents: Dict[str, str] = field(default_factory=dict)
    spans: List[Span] = field(default_factory=list)

    _t0: float = field(default_factory=time.monotonic, repr=False, compare=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _seq_counter: int = field(default=0, repr=False, compare=False)
    _finalized: bool = field(default=False, repr=False, compare=False)

    def elapsed_ms(self) -> float:
        return max(0.0, (time.monotonic() - self._t0) * 1000.0)

    def add_span(self, span: Span) -> None:
        """线程安全地追加 Span，并赋予严格单调序号用于时间相同场合的稳定排序。"""
        with self._lock:
            self._seq_counter += 1
            span._seq = self._seq_counter
            self.spans.append(span)

    def intern_doc(self, doc: Any) -> Any:
        """
        将单篇检索文档的完整 content 存入本 Trace 的 documents 池，
        返回不含重复正文的轻量引用项（含 doc_ref 指向完整原文）。
        """
        safe_doc = _json_safe(doc)
        if not isinstance(safe_doc, dict):
            return safe_doc
        content = safe_doc.get("content")
        if not isinstance(content, str) or not content:
            return safe_doc
        ref = _doc_ref_key(content)
        with self._lock:
            if ref not in self.documents:
                self.documents[ref] = content
        compact = {k: v for k, v in safe_doc.items() if k != "content"}
        compact["doc_ref"] = ref
        return compact

    def intern_docs(self, docs: Any) -> Any:
        """批量将文档列表存入文档池。"""
        if not isinstance(docs, list):
            return _json_safe(docs)
        return [self.intern_doc(item) for item in docs]

    def finalize(self, total_latency_ms: Optional[float] = None) -> None:
        """汇总所有 Span 的耗时、Token 与调用统计（幂等，重复调用安全）。"""
        with self._lock:
            now_elapsed = self.elapsed_ms()
            for sp in self.spans:
                with sp._lock:
                    if not sp.ended_at:
                        sp.end_time_ms = max(sp.start_time_ms, now_elapsed)
                        sp.duration_ms = max(0.0, sp.end_time_ms - sp.start_time_ms)
                        sp.ended_at = _now_iso()

            self.ended_at = _now_iso()
            max_span_end = max((s.end_time_ms for s in self.spans), default=0.0)
            measured = total_latency_ms if total_latency_ms is not None else now_elapsed
            self.total_latency_ms = round(max(measured, max_span_end), 2)

            # 保持 (start_time_ms, _seq) 稳定排序，确保 0ms 父节点绝不排在子节点后面
            self.spans.sort(key=lambda s: (s.start_time_ms, s._seq))

            in_tok = 0
            out_tok = 0
            llm_calls = 0
            tool_calls = 0
            tool_ok = 0
            retrievals = 0

            for sp in self.spans:
                with sp._lock:
                    in_tok += sp.input_tokens
                    out_tok += sp.output_tokens
                    attrs = sp.attributes
                    if sp.kind in {"llm_call", "query_rewrite", "rerank"}:
                        if attrs.get("llm_called", True) and not attrs.get("skipped"):
                            llm_calls += 1
                    elif sp.kind in {"intent", "composer"}:
                        if attrs.get("llm_called") or sp.input_tokens > 0 or sp.output_tokens > 0:
                            llm_calls += 1
                    if sp.kind == "tool_call":
                        tool_calls += 1
                        if sp.status == "ok" and attrs.get("result_success") is not False:
                            tool_ok += 1
                    if sp.kind == "retrieval":
                        retrievals += 1

            self.total_input_tokens = in_tok
            self.total_output_tokens = out_tok
            self.total_tokens = in_tok + out_tok
            self.llm_call_count = llm_calls
            self.tool_call_count = tool_calls
            self.tool_success_count = tool_ok
            self.retrieval_count = retrievals
            self._finalized = True

    def to_dict(self, *, include_tree: bool = False) -> Dict[str, Any]:
        with self._lock:
            spans_snapshot = list(self.spans)
            docs_snapshot = dict(self.documents)
            meta_snapshot = copy.deepcopy(self.metadata)
        span_dicts = [sp.to_dict() for sp in spans_snapshot]
        data: Dict[str, Any] = {
            "trace_id": self.trace_id,
            "request_id": self.request_id,
            "user_id": self.user_id,
            "conv_id": self.conv_id,
            "query": _mask_secret_text(self.query),
            "response": _mask_secret_text(self.response),
            "intent": self.intent,
            "intent_group": self.intent_group,
            "primary_agent": self.primary_agent,
            "supporting_agents": list(self.supporting_agents),
            "agent_types": list(self.agent_types),
            "tools_used": list(self.tools_used),
            "routing_reason": self.routing_reason,
            "routing_confidence": round(float(self.routing_confidence or 0.0), 4),
            "escalated": bool(self.escalated),
            "status": self.status,
            "error_code": self.error_code,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "total_latency_ms": round(float(self.total_latency_ms), 2),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "llm_call_count": self.llm_call_count,
            "tool_call_count": self.tool_call_count,
            "tool_success_count": self.tool_success_count,
            "retrieval_count": self.retrieval_count,
            "metadata": _json_safe(meta_snapshot),
            "documents": docs_snapshot,
            "spans": span_dicts,
        }
        if include_tree:
            data["span_tree"] = build_span_tree(span_dicts)
        return data


def build_span_tree(spans: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """将平铺的 spans 列表按 parent_id 组装为嵌套树结构。"""
    nodes: Dict[str, Dict[str, Any]] = {}
    ordered_ids: List[str] = []
    for sp in spans or []:
        sid = sp["span_id"]
        node = dict(sp)
        node["children"] = []
        nodes[sid] = node
        ordered_ids.append(sid)

    roots: List[Dict[str, Any]] = []
    for sid in ordered_ids:
        node = nodes[sid]
        pid = node.get("parent_id")
        if pid and pid in nodes and pid != sid:
            nodes[pid]["children"].append(node)
        else:
            roots.append(node)
    return roots


def attach_span_tree(trace_dict: Dict[str, Any]) -> Dict[str, Any]:
    """返回附带 span_tree 的 Trace 副本（不修改原对象）。"""
    out = dict(trace_dict)
    out["span_tree"] = build_span_tree(trace_dict.get("spans") or [])
    return out


# ── 上下文管理 API ────────────────────────────────────────────────────────────

def get_current_trace() -> Optional[RequestTrace]:
    return _current_trace.get()


def get_current_span_id() -> Optional[str]:
    return _current_span_id.get()


@contextmanager
def trace_context(trace: RequestTrace) -> Iterator[RequestTrace]:
    """在当前异步任务/线程上下文中绑定根 RequestTrace，并重置当前父 Span ID。"""
    trace_token = _current_trace.set(trace)
    span_token = _current_span_id.set(None)
    try:
        yield trace
    finally:
        _current_span_id.reset(span_token)
        _current_trace.reset(trace_token)


@contextmanager
def start_span(
    name: str,
    kind: str = "internal",
    *,
    model: Optional[str] = None,
    **attrs: Any,
) -> Iterator[Span]:
    """
    创建并激活一个子 Span。

    依赖 ContextVar(_current_span_id) 维护父子关系：
    - 同一请求内的嵌套调用自动挂到外层 Span 之下；
    - asyncio.gather 派生出的并行协程各自继承独立的 ContextVar 副本，
      不会把并行分支的子 Span 挂错到兄弟分支下；
    - asyncio.to_thread 自动继承父协程的 ContextVar；
    - 当没有激活 RequestTrace 时退化为轻量局部对象，零副作用。
    """
    trace = _current_trace.get()
    parent_id = _current_span_id.get()
    t0 = time.monotonic()
    start_ms = trace.elapsed_ms() if trace is not None else 0.0

    span = Span(
        span_id=uuid.uuid4().hex[:16],
        parent_id=parent_id,
        name=name,
        kind=kind,
        start_time_ms=start_ms,
        started_at=_now_iso(),
        model=model,
        attributes=_json_safe(attrs) if attrs else {},
    )
    if trace is not None:
        trace.add_span(span)

    token = _current_span_id.set(span.span_id)
    try:
        yield span
    except BaseException as exc:
        span.set_error(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        duration_ms = max(0.0, (time.monotonic() - t0) * 1000.0)
        end_ms = trace.elapsed_ms() if trace is not None else duration_ms
        if end_ms < span.start_time_ms + duration_ms:
            end_ms = span.start_time_ms + duration_ms
        span.finish(end_ms, duration_ms)
        _current_span_id.reset(token)


# ── 存储端：内存环缓冲 + 并发安全写盘 + 文件尾倒序读取 ─────────────────────────

def default_trace_path(source: str = "online") -> pathlib.Path:
    """按来源（online / eval）返回默认 JSONL 落盘路径。"""
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    if source == "eval":
        env_eval = os.getenv("ECHOMIND_EVAL_TRACE_PATH", "").strip()
        if env_eval:
            return pathlib.Path(env_eval)
        return repo_root / "data" / "traces" / "eval_traces.jsonl"
    env_path = os.getenv("ECHOMIND_TRACE_PATH", "").strip()
    if env_path:
        return pathlib.Path(env_path)
    return repo_root / "data" / "traces" / "traces.jsonl"


def _iter_jsonl_lines_reversed(file_path: pathlib.Path, chunk_size: int = 65536) -> Iterator[str]:
    """
    从 JSONL 文件末尾按块倒序逐行产出（最新行先产出）。
    无论文件多大，读取最近 N 条只触碰末尾少量字节，无需把整个历史文件读进内存。
    """
    if not file_path.exists():
        return
    with file_path.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        position = fh.tell()
        buffer = b""
        while position > 0:
            read_size = min(chunk_size, position)
            position -= read_size
            fh.seek(position)
            chunk = fh.read(read_size)
            buffer = chunk + buffer
            lines = buffer.split(b"\n")
            buffer = lines[0]
            for raw_line in reversed(lines[1:]):
                stripped = raw_line.strip()
                if stripped:
                    yield stripped.decode("utf-8", errors="replace")
        if buffer.strip():
            yield buffer.strip().decode("utf-8", errors="replace")


class TraceStore:
    """
    Trace 统一存储器。

    - 内存保留近期记录（支持在线 `/trace/full`、`/dashboard` 瞬时查询）
    - 磁盘按单行 JSONL 追加写入（仅当 persist=True 或显式提供 path 时落盘）
    - 使用 threading.Lock 保障多线程与多协程高并发写盘绝不交错损坏
    - 提供 append_async / get_async / recent_async 避免阻塞 FastAPI 异步事件循环
    - 磁盘读取采用文件尾倒序分块扫描，不整文件载入内存
    """

    def __init__(
        self,
        path: Optional[Union[str, pathlib.Path]] = None,
        max_memory: int = 200,
        persist: Optional[bool] = None,
    ):
        if persist is None:
            persist = path is not None
        if persist:
            self._path: Optional[pathlib.Path] = (
                pathlib.Path(path) if path is not None else default_trace_path("online")
            )
        else:
            self._path = pathlib.Path(path) if path is not None else None
        self._persist = bool(persist and self._path is not None)
        self._memory: Deque[Dict[str, Any]] = deque(maxlen=max(1, int(max_memory)))
        self._lock = threading.Lock()

    @property
    def path(self) -> Optional[pathlib.Path]:
        return self._path

    @property
    def persist(self) -> bool:
        return self._persist

    def _serialize_record(self, trace: Union[RequestTrace, Dict[str, Any]]) -> Dict[str, Any]:
        return trace.to_dict() if isinstance(trace, RequestTrace) else _json_safe(trace)

    def _write_line_to_disk(self, line: str) -> None:
        if not (self._persist and self._path is not None):
            return
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()

    def append(self, trace: Union[RequestTrace, Dict[str, Any]]) -> Dict[str, Any]:
        """同步追加记录一条 Trace，线程安全落盘。"""
        record = self._serialize_record(trace)
        line = json.dumps(record, ensure_ascii=False) + "\n" if self._persist else ""
        with self._lock:
            self._memory.append(record)
            if self._persist and self._path is not None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
                    fh.flush()
        return copy.deepcopy(record)

    async def append_async(self, trace: Union[RequestTrace, Dict[str, Any]]) -> Dict[str, Any]:
        """异步追加记录：先瞬时写入内存，再将磁盘刷写卸载到后台线程（保证恰好写盘一次）。"""
        record = self._serialize_record(trace)
        with self._lock:
            self._memory.append(record)
        if self._persist and self._path is not None:
            line = json.dumps(record, ensure_ascii=False) + "\n"
            written = False

            def _write_once() -> None:
                nonlocal written
                with self._lock:
                    if written:
                        return
                    assert self._path is not None
                    self._path.parent.mkdir(parents=True, exist_ok=True)
                    with self._path.open("a", encoding="utf-8") as fh:
                        fh.write(line)
                        fh.flush()
                    written = True

            try:
                await asyncio.shield(asyncio.to_thread(_write_once))
            except asyncio.CancelledError:
                # 若当前任务已被超时取消，仍兜底同步刷盘确保超时 Trace 绝不丢失且不重复写入
                _write_once()
        return copy.deepcopy(record)

    def get(self, request_id: str) -> Optional[Dict[str, Any]]:
        """按 request_id 或 trace_id 查询完整 Trace（先查内存，未命中则从文件尾倒序查找）。"""
        with self._lock:
            for item in reversed(self._memory):
                if item.get("request_id") == request_id or item.get("trace_id") == request_id:
                    return copy.deepcopy(item)
        if self._persist and self._path is not None and self._path.exists():
            for raw_line in _iter_jsonl_lines_reversed(self._path):
                if request_id not in raw_line:
                    continue
                try:
                    item = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                if item.get("request_id") == request_id or item.get("trace_id") == request_id:
                    return item
        return None

    async def get_async(self, request_id: str) -> Optional[Dict[str, Any]]:
        """异步查询（先查内存，仅在需要回读磁盘时卸载到后台线程）。"""
        with self._lock:
            for item in reversed(self._memory):
                if item.get("request_id") == request_id or item.get("trace_id") == request_id:
                    return copy.deepcopy(item)
        if not (self._persist and self._path is not None):
            return None
        return await asyncio.to_thread(self.get, request_id)

    def recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        """返回最近 N 条 Trace（最新在前），不足时仅从文件尾倒序补齐。"""
        limit = max(1, int(limit or 20))
        with self._lock:
            items = [copy.deepcopy(item) for item in reversed(self._memory)]
        if len(items) >= limit or not (self._persist and self._path is not None and self._path.exists()):
            return items[:limit]

        seen = {item.get("request_id") for item in items if item.get("request_id")}
        for raw_line in _iter_jsonl_lines_reversed(self._path):
            try:
                item = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            rid = item.get("request_id")
            if rid and rid in seen:
                continue
            items.append(item)
            if rid:
                seen.add(rid)
            if len(items) >= limit:
                break
        return items[:limit]

    async def recent_async(self, limit: int = 20) -> List[Dict[str, Any]]:
        """异步返回最近 N 条 Trace（需回读磁盘时在后台线程执行）。"""
        limit = max(1, int(limit or 20))
        with self._lock:
            if len(self._memory) >= limit or not self._persist:
                return [copy.deepcopy(item) for item in list(reversed(self._memory))[:limit]]
        return await asyncio.to_thread(self.recent, limit)

    def clear_memory(self) -> None:
        with self._lock:
            self._memory.clear()

    @staticmethod
    def load_from_jsonl(
        path: Union[str, pathlib.Path],
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        从 JSONL 文件读取 Trace 列表（按写入时间正序返回）。
        指定 limit 时从文件尾部倒序仅读取最后 limit 条，不加载整个历史文件。
        """
        file_path = pathlib.Path(path)
        if not file_path.exists():
            return []
        if limit is not None and limit > 0:
            tail: List[Dict[str, Any]] = []
            for raw_line in _iter_jsonl_lines_reversed(file_path):
                try:
                    tail.append(json.loads(raw_line))
                except json.JSONDecodeError:
                    continue
                if len(tail) >= limit:
                    break
            tail.reverse()
            return tail

        records: List[Dict[str, Any]] = []
        with file_path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return records


_default_store_lock = threading.Lock()
_default_store: Optional[TraceStore] = None


def get_default_trace_store() -> TraceStore:
    """返回默认纯内存 TraceStore，避免裸构造或单元测试误写生产 traces.jsonl。"""
    global _default_store
    with _default_store_lock:
        if _default_store is None:
            _default_store = TraceStore(persist=False)
        return _default_store


def set_default_trace_store(store: Optional[TraceStore]) -> None:
    global _default_store
    with _default_store_lock:
        _default_store = store
