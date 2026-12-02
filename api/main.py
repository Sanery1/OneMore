"""
FitQNA 健身知识问答系统 — FastAPI 入口

启动时打印小熊饼干图案。
所有核心组件在 lifespan 中初始化，通过环境变量配置。
"""
import asyncio
import logging
import os
import pathlib
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal, Optional, Tuple


_ROOT = str(pathlib.Path(__file__).parent.parent.resolve())
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response, UploadFile, File, Form, Query, Request as HTTPRequest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

load_dotenv()

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BANNER = r"""
    ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ
   ╔══════════════════════╗
   ║   FitQNA  v2.0     ║
   ║   健身知识问答 AI 系统    ║
   ╚══════════════════════╝
    ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ
"""

# ── 全局组件（lifespan 中初始化）─────────────────────────────────────────────
_orchestrator = None
_memory       = None
_memory_v2    = None
_tool_manager = None
_monitor      = None
_evaluator    = None
_eval_orchestrator = None
_eval_tool_manager = None
_skill_manager = None
_profile_updater = None
_mcp_client = None
from evaluation.jobs import EvaluationJobs
_eval_jobs = EvaluationJobs()

def _anthropic_cfg() -> Dict[str, Any]:
    key = os.getenv("ANTHROPIC_API_KEY", "")
    if not key:
        raise RuntimeError("未设置 ANTHROPIC_API_KEY")
    cfg: Dict[str, Any] = {
        "api_key":  key,
        "model":    os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022").strip(),
    }
    base_url = os.getenv("ANTHROPIC_BASE_URL", "").strip()
    if base_url:
        cfg["base_url"] = base_url
    return cfg


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _eval_orchestrator, _eval_tool_manager, _orchestrator, _memory, _memory_v2, _tool_manager, _monitor, _evaluator, _skill_manager, _profile_updater, _mcp_client

    from core.access import identity
    identity("")  # 启动时验证生产鉴权配置
    print(BANNER, flush=True)

    from agents.agent_orchestrator import AgentOrchestrator, Request, build_shared_rag_tools
    from core.intent_recognizer import IntentRecognizer
    from evaluation.evaluator import EndToEndEvaluator
    from tooling.knowledge_base import KnowledgeBase
    from tooling.tool_manager import MCPToolManager, Tool
    from memory.conversation_memory import MemoryManager
    from monitor.performance_monitor import PerformanceMonitor
    from core.skill_loader import SkillManager

    cfg = _anthropic_cfg()
    logger.info(f"模型: {cfg['model']}  base_url: {cfg.get('base_url', '(官方)')}")

    # 意图识别器（Orchestrator 内部也会创建，这里单独暴露给 Evaluator）
    recognizer = IntentRecognizer(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    # Skills：启动时从目录加载业务能力说明，并在 Agent 调用 LLM 时动态注入。
    skills_dir = os.getenv("ECHOMIND_SKILLS_DIR", str(pathlib.Path(_ROOT) / "skills"))
    _skill_manager = SkillManager(
        root_dir=skills_dir,
        max_prompt_chars=int(os.getenv("ECHOMIND_SKILLS_MAX_PROMPT_CHARS", "5000")),
    )
    _skill_manager.load()

    from monitor.tracing import TraceStore, default_trace_path

    # Agent 编排器（线上独立落盘 traces.jsonl）
    _orchestrator = AgentOrchestrator(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        skill_manager=_skill_manager,
        trace_store=TraceStore(path=default_trace_path("online")),
        trace_source="online",
    )

    # 记忆管理器：默认启用 Memory V2（PostgreSQL + pgvector 权威主库 + Redis 热缓存/锁），
    # 可通过 ECHOMIND_MEMORY_VERSION=v0 回退至旧版 MemoryManager。
    mem_version = os.getenv("ECHOMIND_MEMORY_VERSION", "v2").strip().lower()
    if mem_version == "v0":
        _memory = MemoryManager(
            redis_url=os.getenv("REDIS_URL", "redis://redis:6379/0"),
            chroma_host=os.getenv("CHROMA_HOST", "chromadb"),
            chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
            chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/app/data/chroma"),
            api_key=cfg["api_key"],
            base_url=cfg.get("base_url"),
            model=cfg["model"],
        )
        _memory_v2 = None
    else:
        from memory.consolidation import MemoryConsolidator
        from memory.service import MemoryService
        from memory.stores.in_memory import InMemoryMemoryStore
        from memory.stores.postgres import PostgresMemoryStore
        from memory.stores.redis_cache import RedisSessionCacheStore

        pg_dsn = os.getenv("DATABASE_URL", os.getenv("POSTGRES_DSN", "")).strip()
        if pg_dsn:
            pg_store = PostgresMemoryStore(pg_dsn)
            try:
                await pg_store.init_schema()
                store = pg_store
            except Exception as ex:
                if os.getenv("ECHOMIND_ENV", "development").lower() == "production":
                    raise RuntimeError("生产环境 Memory V2 PostgreSQL 不可用") from ex
                logger.warning("PostgreSQL 不可用，开发环境降级为内存存储: %s", ex)
                store = InMemoryMemoryStore()
        else:
            if os.getenv("ECHOMIND_ENV", "development").lower() == "production":
                raise RuntimeError("生产环境必须配置 DATABASE_URL 以启用 Memory V2")
            logger.info("未配置 DATABASE_URL，开发环境 Memory V2 使用内存存储")
            store = InMemoryMemoryStore()

        cache = RedisSessionCacheStore(redis_url=os.getenv("REDIS_URL", "redis://redis:6379/0"))
        consolidator = MemoryConsolidator(
            api_key=cfg["api_key"],
            base_url=cfg.get("base_url"),
            model=os.getenv("MEMORY_MODEL", "").strip() or cfg["model"],
        )
        _memory_v2 = MemoryService(
            store=store,
            cache=cache,
            consolidator=consolidator,
            read_timeout_s=float(os.getenv("MEMORY_READ_TIMEOUT_S", "2.0")),
        )
        _memory = None

    # MCP 工具管理器 + RAG 知识库（基于 ChromaDB 的真实检索）
    _tool_manager = MCPToolManager(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )
    kb = KnowledgeBase(
        chroma_host=os.getenv("CHROMA_HOST", "chromadb"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/app/data/chroma"),
    )
    logger.info(f"知识库已加载: {await kb.doc_count_async()} 个文档片段")

    def knowledge_fallback(params: Dict[str, Any], context: Optional[Dict[str, Any]], error: str):
        query = params.get("query", "")
        return [{
            "title": "知识库降级结果",
            "content": f"知识库暂时不可用，未能完成对“{query}”的语义检索。请稍后重新尝试检索。",
            "score": 0.0,
            "fallback": True,
            "error": error,
        }]

    _tool_manager.register(Tool(
        name="knowledge_search",
        description="搜索知识库（基于 ChromaDB 向量检索）",
        handler=kb.search_handler,
        schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 2000},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
                "topic": {"type": "string", "enum": ["general", "training", "nutrition"]},
            },
            "required": ["query"],
        },
        cache_ttl=300.0,
        supports_rerank=True,
        fallback=knowledge_fallback,
    ))
    from tooling.mcp_client import StandardMCPClient, load_servers
    from tooling.mcp_server import configure
    configure(kb, _tool_manager)
    mcp_config = pathlib.Path(os.getenv("MCP_SERVERS_CONFIG", str(pathlib.Path(_ROOT) / "config/mcp_servers.json")))
    enabled = os.getenv("MCP_EXTERNAL_ENABLED", "true").lower() in {"1", "true", "yes"}
    _mcp_client = StandardMCPClient(_tool_manager, load_servers(mcp_config) if enabled else [], _refresh_agent_tools)
    _refresh_agent_tools()
    await _mcp_client.start()

    # 性能监控（可选启动 Prometheus）
    prom_port = int(os.getenv("PROMETHEUS_PORT", "0")) or None
    _monitor = PerformanceMonitor(
        orchestrator=_orchestrator,
        tool_manager=_tool_manager,
        interval_s=float(os.getenv("MONITOR_INTERVAL", "10")),
        webhook_url=os.getenv("ALERT_WEBHOOK_URL") or None,
        prometheus_port=prom_port,
    )
    await _monitor.start()

    # 评测与线上使用独立路由状态、工具缓存、熔断器和 Trace 落盘文件（eval_traces.jsonl）。
    _eval_tool_manager = _tool_manager.fork()
    _eval_orchestrator = AgentOrchestrator(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        skill_manager=_skill_manager,
        trace_store=TraceStore(path=default_trace_path("eval")),
        trace_source="eval",
    )
    _refresh_agent_tools()
    _evaluator = EndToEndEvaluator(
        orchestrator=_eval_orchestrator,
        recognizer=recognizer,
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        baseline_path=os.getenv("EVAL_BASELINE_PATH", "/app/data/eval/baseline.json"),
        baselines_dir=os.getenv("EVAL_BASELINES_DIR", "./data/eval/baselines"),
    )

    if _memory_v2 is not None:
        _memory_v2.set_metrics_hook(_monitor.record_memory_event)
        _memory_v2.start_worker(workers=int(os.getenv("MEMORY_OUTBOX_WORKERS", "2")))
        _profile_updater = None
    else:
        from core.concurrency import ProfileUpdater
        _profile_updater = ProfileUpdater(_memory, workers=int(os.getenv("PROFILE_UPDATE_WORKERS", "4")))
        _profile_updater.start()
    logger.info("FitQNA 已就绪")
    async with standard_mcp_server.session_manager.run():
        try:
            yield
        finally:
            await _eval_jobs.close()
            if _evaluator is not None and getattr(_evaluator, "_judge_v2", None) is not None:
                await _evaluator._judge_v2.aclose()
            if _profile_updater is not None:
                await _profile_updater.close()
            await _mcp_client.close()
            await _monitor.stop()
            if _memory_v2 is not None:
                await _memory_v2.close()
            if _memory is not None:
                await _memory.close()
            configure(None)
            logger.info("FitQNA 已关闭")


def _refresh_agent_tools():
    from agents.tools import build_shared_rag_tools, build_fitness_tools
    if _orchestrator is not None and _tool_manager is not None:
        tools = build_shared_rag_tools(_tool_manager)
        tools.update(build_fitness_tools(_tool_manager))
        if _mcp_client is not None:
            tools.update(_mcp_client.agent_tools())
        _orchestrator.set_shared_tools(tools)
    if _eval_orchestrator is not None:
        from dataclasses import replace
        for name in list(_eval_tool_manager._tools):
            if name not in _tool_manager._tools:
                _eval_tool_manager.unregister(name)
        for name, tool in _tool_manager._tools.items():
            if name not in _eval_tool_manager._tools or _eval_tool_manager._tools[name].handler is not tool.handler or _eval_tool_manager._tools[name].schema != tool.schema:
                _eval_tool_manager.register(replace(tool))
        eval_tools = build_shared_rag_tools(_eval_tool_manager)
        eval_tools.update(build_fitness_tools(_eval_tool_manager))
        if _mcp_client is not None:
            eval_tools.update(_mcp_client.agent_tools(_eval_tool_manager))
        _eval_orchestrator.set_shared_tools({name: spec for name, spec in eval_tools.items() if spec.retry_safe})


from tooling.mcp_server import http_app as standard_mcp_app, server as standard_mcp_server


# ── FastAPI ───────────────────────────────────────────────────────────────────
app = FastAPI(
    title="FitQNA 健身知识问答",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

from api.routes.memory import router as memory_v2_router
app.include_router(memory_v2_router)


@app.middleware("http")
async def access_control(request: HTTPRequest, call_next):
    from core.access import identity
    from fastapi.responses import JSONResponse
    try:
        account = identity(request.headers.get("authorization", ""))
    except (ValueError, TypeError):
        return JSONResponse({"detail": "服务鉴权配置无效"}, status_code=503)
    request.state.account = account
    if account is not None and request.url.path != "/health" and request.method != "OPTIONS":
        if not account:
            return JSONResponse({"detail": "需要有效 Bearer Token"}, status_code=401)
        reader = (
            request.url.path in {"/chat", "/search", "/knowledge/stats", "/skills", "/mcp", "/mcp/"}
            or request.url.path == "/memory"
            or request.url.path.startswith("/memory/")
        )
        if not reader and account["role"] != "admin":
            return JSONResponse({"detail": "该接口需要管理员权限"}, status_code=403)
    is_chat = request.url.path == "/chat" and request.method == "POST"
    started = time.monotonic()
    if is_chat and _monitor is not None and "requests_total" in _monitor._prom:
        _monitor._prom["requests_total"].inc()
    response = await call_next(request)
    if is_chat:
        elapsed = (time.monotonic() - started) * 1000
        response.headers["Server-Timing"] = f"chat;dur={elapsed:.1f}"
        if _monitor is not None and "chat_latency_ms" in _monitor._prom:
            _monitor._prom["chat_latency_ms"].labels(status=str(response.status_code)).observe(elapsed)
    return response


# ── 请求/响应模型 ─────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message:     str = Field(min_length=1, max_length=12000)
    client_request_id: Optional[str] = Field(default=None, min_length=1, max_length=128)
    user_id:     str = "anonymous"
    conv_id:     Optional[str] = None


class ChatResponse(BaseModel):
    conv_id:     str
    request_id:  str = ""
    response:    str
    intent:      str
    intent_group: str = "other"
    agent_type:  str
    agent_types: List[str] = Field(default_factory=list)
    primary_agent: str = ""
    supporting_agents: List[str] = Field(default_factory=list)
    tools_used: List[str] = Field(default_factory=list)
    routing_reason: str = ""
    routing_confidence: float = 0.0
    escalated:   bool
    latency_ms:  float
    knowledge_used: bool = False
    entities: Dict[str, List[str]] = Field(default_factory=dict)
    intent_confidence: float = 0.0
    intent_source_scores: Dict[str, float] = Field(default_factory=dict)
    intent_embedding_source: str = "local-ngram"
    status: Literal["success", "partial", "failed"] = "success"
    retryable: bool = False
    error_code: Optional[str] = None


class ToolTraceResponse(BaseModel):
    request_id: str
    found: bool
    trace: Dict[str, Any] = Field(default_factory=dict)


class RecentToolTracesResponse(BaseModel):
    items: List[Dict[str, Any]] = Field(default_factory=list)


# ── 路由 ──────────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    return {"status": "ok", "agents": {} if os.getenv("ECHOMIND_API_TOKENS") else _orchestrator.get_stats()}


@app.get("/skills", tags=["Skills"])
async def skills_summary():
    """查看当前已加载的 Skills，便于确认热加载结果和排查解析错误。"""
    if _skill_manager is None:
        raise HTTPException(503, "Skills 未初始化")
    return _skill_manager.summary()


@app.post("/skills/reload", tags=["Skills"])
async def reload_skills():
    """运行时重新扫描 Skill 目录，不需要重启服务。"""
    if _skill_manager is None:
        raise HTTPException(503, "Skills 未初始化")
    _skill_manager.reload()
    if _orchestrator is not None:
        _orchestrator.set_skill_manager(_skill_manager)
    return _skill_manager.summary()


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, http_request: HTTPRequest):
    """
    主对话接口。完整流程：
      记忆读取 → 意图识别 → Write-Gate & 路由 → Agent 编排 → 单事务记忆写入
    """
    if _orchestrator is None or (_memory_v2 is None and _memory is None):
        raise HTTPException(503, "服务未就绪")

    account = getattr(http_request.state, "account", None)
    if account:
        req.user_id = account["user_id"]
    from agents.agent_orchestrator import Request as OrcReq

    client_id = req.client_request_id or str(uuid.uuid4())
    conv_id = req.conv_id or str(uuid.uuid5(uuid.NAMESPACE_URL, req.user_id + ":" + client_id))
    started = time.monotonic()

    def render(reply):
        if reply.status == "failed":
            from fastapi.responses import JSONResponse
            return JSONResponse(reply.model_dump(), status_code=503)
        return reply

    if _memory_v2 is not None:
        return await _chat_v2(req, conv_id, client_id, started, render, OrcReq)

    from core.concurrency import ConversationBusyError, LeaseLostError
    try:
        async with asyncio.timeout(50), _memory.conversation(req.user_id, conv_id):
            receipt = await _memory.get_turn_receipt(req.user_id, conv_id, client_id)
            if receipt:
                if receipt["message"] != req.message:
                    raise HTTPException(409, "同一 client_request_id 不能用于不同消息")
                previous = ChatResponse(**receipt["response"])
                if previous.status != "failed" or not previous.retryable:
                    return render(previous)
            # 1. 读取记忆上下文
            mem_ctx = await _memory.get_context(req.user_id, conv_id, query=req.message)

            # 2. 构建编排请求（含对话历史，用于意图识别上下文）
            history = [
                {"role": m.role.value, "content": m.content}
                for m in mem_ctx.recent_messages[-5:]
            ] if mem_ctx.recent_messages else None

            from monitor.tracing import RequestTrace, trace_context

            request_trace = RequestTrace(
                user_id=req.user_id,
                conv_id=conv_id,
                query=req.message,
                metadata={"source": "online"},
            )
            with trace_context(request_trace):
                try:
                    intent_result = await _orchestrator.recognize_intent(req.message, history=history)
                    full_context = mem_ctx.to_prompt_text()

                    orch_req = OrcReq(
                        message=req.message,
                        user_id=req.user_id,
                        conv_id=conv_id,
                        context=full_context,
                        history=history,
                        entities=intent_result.entities,
                        intent=intent_result.intent,
                        intent_group=intent_result.intent_group,
                        urgency=intent_result.urgency,
                        intent_confidence=intent_result.confidence,
                        request_id=request_trace.request_id,
                        conversation_state=getattr(mem_ctx, "state", {}),
                        analysis=getattr(intent_result, "analysis", None),
                    )

                    async def before_unsafe_tool(name):
                        # 在产生副作用之前持久化；超时/崩溃后同一 ID 不会重放未知结果。
                        marker = ChatResponse(conv_id=conv_id, request_id=orch_req.request_id,
                            response="该请求涉及可能修改数据的工具，请先核验执行结果再发起新的请求。",
                            intent=intent_result.intent.value, agent_type="unknown", escalated=False,
                            latency_ms=(time.monotonic() - started) * 1000,
                            status="failed", retryable=False, error_code="tool_outcome_unknown")
                        await _memory.commit_turn(req.user_id, conv_id, client_id, req.message, marker.model_dump())
                    orch_req.before_unsafe_tool = before_unsafe_tool

                    # 3. 执行
                    result = await _orchestrator.run(orch_req)
                except asyncio.CancelledError:
                    if request_trace.status in {"success", "cancelled"}:
                        request_trace.status = "timeout"
                        request_trace.error_code = "TimeoutError"
                    raise
                except Exception as exc:
                    request_trace.status = "failed"
                    request_trace.error_code = type(exc).__name__
                    raise
                finally:
                    if hasattr(_orchestrator, "finalize_and_store_trace"):
                        await _orchestrator.finalize_and_store_trace(request_trace)

            response = ChatResponse(
                conv_id=conv_id,
                request_id=result.request_id,
                response=result.response,
                intent=result.intent.value if result.intent else "other",
                intent_group=intent_result.intent_group,
                agent_type=result.agent_type.value,
                agent_types=[agent_type.value for agent_type in result.agent_types],
                primary_agent=result.primary_agent.value if result.primary_agent else result.agent_type.value,
                supporting_agents=[agent_type.value for agent_type in result.supporting_agents],
                tools_used=result.tools_used,
                routing_reason=result.routing_reason,
                routing_confidence=result.routing_confidence,
                escalated=result.escalated,
                latency_ms=round((time.monotonic() - started) * 1000, 1),
                knowledge_used=any(t.get("tool_name") == "search_knowledge_base" and t.get("result_success") is True for t in result.tool_traces),
                entities=orch_req.entities,
                intent_confidence=round(intent_result.confidence, 4),
                intent_source_scores=intent_result.source_scores,
                intent_embedding_source=getattr(intent_result, "embedding_source", "local-ngram"),
                status=result.status,
                retryable=result.retryable,
                error_code=result.error_code,
            )
            await _memory.commit_turn(req.user_id, conv_id, client_id, req.message, response.model_dump(),
                                      _orchestrator.get_tool_trace(result.request_id), state=orch_req.conversation_state)
            if response.status != "failed" and _profile_updater is not None:
                _profile_updater.submit(req.user_id, conv_id)
            return render(response)
    except TimeoutError as ex:
        raise HTTPException(504, "本轮处理超过 50 秒，请使用相同 client_request_id 重试") from ex
    except (ConversationBusyError, LeaseLostError) as ex:
        raise HTTPException(503, str(ex)) from ex


async def _chat_v2(req: ChatRequest, conv_id: str, client_id: str, started: float, render, OrcReq):
    """Memory V2 端到端聊天链路：版本校对缓存 → 意图+小抄 → 两段式 Write-Gate → 角色投影 → PG 单事务提交。"""
    from core.concurrency import ConversationBusyError, LeaseLostError
    from memory.stores.protocols import ConcurrencyConflictError

    try:
        async with asyncio.timeout(50), _memory_v2.conversation(req.user_id, conv_id):
            receipt = await _memory_v2.get_turn_receipt(req.user_id, conv_id, client_id)
            if receipt:
                if receipt["message"] != req.message:
                    raise HTTPException(409, "同一 client_request_id 不能用于不同消息")
                previous = ChatResponse(**receipt["response"])
                if previous.status != "failed" or not previous.retryable:
                    return render(previous)

            from monitor.tracing import RequestTrace, start_span, trace_context

            request_trace = RequestTrace(
                user_id=req.user_id,
                conv_id=conv_id,
                query=req.message,
                metadata={"source": "online", "memory_version": "v2"},
            )
            with trace_context(request_trace):
                try:
                    # 1-2. PG 轻量版本校验 + Redis Cache-Aside 热状态加载
                    with start_span("memory_v2:prepare", kind="internal") as prep_span:
                        hot = await _memory_v2.prepare_turn(req.user_id, conv_id)
                        prep_span.set_attribute("recent_turns", len(hot.recent_turns))
                    history = []
                    for turn in hot.recent_turns[-4:]:
                        history.append({"role": "user", "content": turn.user_msg})
                        history.append({"role": "assistant", "content": turn.assistant_msg})

                    # 3. 意图识别（开启 Memory V2 顺手抽取，有小抄时附带对齐参考）
                    known_hint = hot.known_keys.to_prompt_line()
                    try:
                        intent_result = await _orchestrator.recognize_intent(
                            req.message,
                            history=history or None,
                            known_keys_hint=known_hint,
                            enable_memory_extraction=True,
                        )
                    except TypeError:
                        try:
                            intent_result = await _orchestrator.recognize_intent(
                                req.message, history=history or None, known_keys_hint=known_hint
                            )
                        except TypeError:
                            intent_result = await _orchestrator.recognize_intent(req.message, history=history or None)

                    analysis = getattr(intent_result, "analysis", None)
                    requested_tool = None
                    roles: List[str] = []
                    if analysis is not None and analysis.questions:
                        for q in analysis.questions:
                            if q.topic not in roles:
                                roles.append(q.topic)
                            if q.calculation_tool and requested_tool is None:
                                requested_tool = q.calculation_tool
                    if not roles:
                        grp = intent_result.intent_group
                        roles = [grp if grp in {"training", "nutrition"} else "general"]

                    # 4-6. 主体裁决 + 两段式 Write-Gate + 一次参数化 SQL 查询 + 动态合并 + 任务槽位推进
                    # 当意图模型正常返回 analysis 时，画像/器械由 LLM 负责，规则画像仅在 analysis 缺失（超时降级）时兜底
                    with start_span("memory_v2:route", kind="internal", roles=roles) as route_span:
                        bundle = await _memory_v2.process_and_route(
                            hot=hot,
                            message=req.message,
                            intent_value=intent_result.intent.value,
                            intent_group=intent_result.intent_group,
                            roles=roles,
                            entities=intent_result.entities,
                            requested_tool=requested_tool,
                            subject_hint=getattr(analysis, "subject_hint", None),
                            raw_llm_candidates=getattr(analysis, "memory_candidates", None),
                            use_rule_profile_fallback=(analysis is None),
                        )
                        route_span.update_attributes({
                            "degraded": bool(bundle.degraded),
                            "safety_flag_count": len(bundle.effective_safety_flags or []),
                            "has_active_task": bundle.active_task is not None,
                        })

                    # 降级保守策略（§4.4）：PG 记忆读取失败时，个人伤病安全评估与依赖历史参数的计算不瞎猜、不放行
                    if bundle.degraded:
                        from core.intent_recognizer import IntentRecognizer
                        needs_conservative_safety = IntentRecognizer.is_personal_safety_assessment(req.message)
                        needs_conservative_calc = bool(
                            requested_tool and bundle.active_task is not None and bundle.active_task.missing_slots
                        )
                        if needs_conservative_safety or needs_conservative_calc:
                            conservative_text = (
                                "当前记忆库暂时不可用，无法核对你的历史伤情与安全限制，为确保安全暂不给出具体负重或训练判断，请稍后重试。"
                                if needs_conservative_safety
                                else "当前记忆库暂时不可用，无法读取你的历史身体指标，请稍后重试或在消息中直接提供完整参数。"
                            )
                            degraded_resp = ChatResponse(
                                conv_id=conv_id,
                                request_id=request_trace.request_id,
                                response=conservative_text,
                                intent=intent_result.intent.value,
                                intent_group=intent_result.intent_group,
                                agent_type="escalation" if needs_conservative_safety else "general",
                                agent_types=["escalation" if needs_conservative_safety else "general"],
                                primary_agent="escalation" if needs_conservative_safety else "general",
                                supporting_agents=[],
                                tools_used=[],
                                routing_reason="memory_degraded_conservative",
                                routing_confidence=1.0,
                                escalated=needs_conservative_safety,
                                latency_ms=round((time.monotonic() - started) * 1000, 1),
                                knowledge_used=False,
                                entities=dict(intent_result.entities or {}),
                                intent_confidence=round(intent_result.confidence, 4),
                                intent_source_scores=intent_result.source_scores,
                                intent_embedding_source=getattr(intent_result, "embedding_source", "local-ngram"),
                                status="partial",
                                retryable=True,
                                error_code="memory_degraded",
                            )
                            request_trace.response = conservative_text
                            request_trace.intent = intent_result.intent.value
                            request_trace.intent_group = intent_result.intent_group
                            request_trace.primary_agent = degraded_resp.primary_agent
                            request_trace.agent_types = list(degraded_resp.agent_types)
                            request_trace.routing_reason = degraded_resp.routing_reason
                            request_trace.escalated = degraded_resp.escalated
                            request_trace.status = "partial"
                            request_trace.error_code = "memory_degraded"
                            with start_span("memory_v2:commit", kind="internal"):
                                await _memory_v2.commit_turn(
                                    bundle=bundle,
                                    request_id=client_id,
                                    message=req.message,
                                    response=degraded_resp.model_dump(),
                                )
                            from fastapi.responses import JSONResponse
                            return JSONResponse(
                                degraded_resp.model_dump(),
                                status_code=200,
                                headers={"X-Memory-Degraded": "true"},
                            )

                    # 打通 PendingTask → AgentOrchestrator：当身体指标计算任务在本轮被续填/就绪，
                    # 即使意图识别因插话滑出 3 轮窗口而返回 OTHER 或空 questions，也自动接续路由与计算约束
                    orch_intent = intent_result.intent
                    orch_intent_group = intent_result.intent_group
                    effective_analysis = analysis
                    if bundle.active_task is not None:
                        from core.intent_recognizer import BusinessAnalysis, BusinessQuestion, IntentCategory
                        has_task_q = (
                            effective_analysis is not None
                            and any(q.calculation_tool == bundle.active_task.tool_name for q in effective_analysis.questions)
                        )
                        if not has_task_q:
                            existing_qs = effective_analysis.questions if effective_analysis is not None else ()
                            task_q = BusinessQuestion(
                                text=req.message,
                                topic="general",
                                needs_clarification=bool(bundle.active_task.missing_slots),
                                health_assessment=False,
                                kind="calculation",
                                calculation_tool=bundle.active_task.tool_name,
                                task_id=f"calc_{len(existing_qs) + 1}",
                            )
                            effective_analysis = BusinessAnalysis(
                                questions=existing_qs + (task_q,),
                                entities=effective_analysis.entities if effective_analysis is not None else dict(intent_result.entities or {}),
                                subject_hint=getattr(effective_analysis, "subject_hint", None),
                                memory_candidates=getattr(effective_analysis, "memory_candidates", ()),
                            )
                        if orch_intent == IntentCategory.OTHER:
                            orch_intent = IntentCategory.FITNESS_GENERAL
                            orch_intent_group = "fitness_general"
                        if "general" not in roles:
                            roles = ["general"] + roles

                    # 7. 预编译主角色上下文（多 Agent 并行时 _execute 会按各自角色分别投影）
                    primary_compiled = await _memory_v2.compile_for_role(bundle, roles[0])

                    # V2 仅传本轮抽取的实体，避免累积的 frame.entities 绕过角色投影或把已拒绝器械透传给其他 Agent
                    current_entities = {k: list(v) for k, v in (intent_result.entities or {}).items()}

                    orch_req = OrcReq(
                        message=req.message,
                        user_id=req.user_id,
                        conv_id=conv_id,
                        context=primary_compiled.system_memory_block,
                        history=history or None,
                        entities=current_entities,
                        intent=orch_intent,
                        intent_group=orch_intent_group,
                        urgency=intent_result.urgency,
                        intent_confidence=intent_result.confidence,
                        request_id=request_trace.request_id,
                        conversation_state=None,  # V2 由主体帧与记忆引擎接管，不走 V0 merge_state
                        analysis=effective_analysis,
                        memory_messages=primary_compiled.history_messages,
                        memory_bundle=bundle,
                        memory_compiler=_memory_v2.compile_for_role,
                        safety_flags=bundle.effective_safety_flags,
                    )

                    async def before_unsafe_tool(name):
                        marker = ChatResponse(
                            conv_id=conv_id, request_id=orch_req.request_id,
                            response="该请求涉及可能修改数据的工具，请先核验执行结果再发起新的请求。",
                            intent=intent_result.intent.value, agent_type="unknown", escalated=False,
                            latency_ms=(time.monotonic() - started) * 1000,
                            status="failed", retryable=False, error_code="tool_outcome_unknown",
                        )
                        await _memory_v2.save_unsafe_marker(req.user_id, conv_id, client_id, req.message, marker.model_dump())

                    orch_req.before_unsafe_tool = before_unsafe_tool

                    # 8. 执行编排
                    result = await _orchestrator.run(orch_req)

                    response = ChatResponse(
                        conv_id=conv_id,
                        request_id=result.request_id,
                        response=result.response,
                        intent=result.intent.value if result.intent else "other",
                        intent_group=intent_result.intent_group,
                        agent_type=result.agent_type.value,
                        agent_types=[agent_type.value for agent_type in result.agent_types],
                        primary_agent=result.primary_agent.value if result.primary_agent else result.agent_type.value,
                        supporting_agents=[agent_type.value for agent_type in result.supporting_agents],
                        tools_used=result.tools_used,
                        routing_reason=result.routing_reason,
                        routing_confidence=result.routing_confidence,
                        escalated=result.escalated,
                        latency_ms=round((time.monotonic() - started) * 1000, 1),
                        knowledge_used=any(t.get("tool_name") == "search_knowledge_base" and t.get("result_success") is True for t in result.tool_traces),
                        entities=orch_req.entities,
                        intent_confidence=round(intent_result.confidence, 4),
                        intent_source_scores=intent_result.source_scores,
                        intent_embedding_source=getattr(intent_result, "embedding_source", "local-ngram"),
                        status=result.status,
                        retryable=result.retryable,
                        error_code=result.error_code,
                    )

                    # 9. PG 单事务原子落盘 + 刷新 Redis 缓存
                    with start_span("memory_v2:commit", kind="internal"):
                        await _memory_v2.commit_turn(
                            bundle=bundle,
                            request_id=client_id,
                            message=req.message,
                            response=response.model_dump(),
                            tool_traces=result.tool_traces,
                            extra_trace=_orchestrator.get_tool_trace(result.request_id),
                        )
                    rendered = render(response)
                    if bundle.degraded:
                        from fastapi.responses import JSONResponse
                        if isinstance(rendered, JSONResponse):
                            rendered.headers["X-Memory-Degraded"] = "true"
                            return rendered
                        return JSONResponse(response.model_dump(), status_code=200, headers={"X-Memory-Degraded": "true"})
                    return rendered
                except asyncio.CancelledError:
                    if request_trace.status in {"success", "cancelled"}:
                        request_trace.status = "timeout"
                        request_trace.error_code = "TimeoutError"
                    raise
                except Exception as exc:
                    request_trace.status = "failed"
                    request_trace.error_code = type(exc).__name__
                    raise
                finally:
                    if hasattr(_orchestrator, "finalize_and_store_trace"):
                        await _orchestrator.finalize_and_store_trace(request_trace)
    except TimeoutError as ex:
        raise HTTPException(504, "本轮处理超过 50 秒，请使用相同 client_request_id 重试") from ex
    except (ConversationBusyError, LeaseLostError, ConcurrencyConflictError) as ex:
        raise HTTPException(503, str(ex)) from ex


@app.get("/monitor")
async def monitor_summary():
    """实时监控摘要：Agent 成功率、工具统计、告警、优化建议。"""
    if _monitor is None:
        raise HTTPException(503, "服务未就绪")
    return _monitor.summary()


@app.get("/trace/tool/{request_id}", response_model=ToolTraceResponse)
async def get_tool_trace(request_id: str):
    """查看某次请求的工具调用与记忆注入明细。"""
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    trace = None
    if _memory_v2 is not None:
        trace = await _memory_v2.get_trace(request_id)
    if trace is None and _memory is not None:
        trace = await _memory.get_trace(request_id)
    trace = trace or _orchestrator.get_tool_trace(request_id)
    return ToolTraceResponse(
        request_id=request_id,
        found=trace is not None,
        trace=trace or {},
    )


@app.get("/trace/tools", response_model=RecentToolTracesResponse)
async def list_recent_tool_traces(limit: int = 20):
    """查看最近 N 次请求的工具与记忆轨迹明细。"""
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    if _memory_v2 is not None:
        items = await _memory_v2.recent_traces(limit)
    elif _memory is not None:
        items = await _memory.recent_traces(limit)
    else:
        items = _orchestrator.get_recent_tool_traces(limit=limit)
    return RecentToolTracesResponse(items=items)


async def _orch_get_trace(orch: Any, request_id: str) -> Optional[Dict[str, Any]]:
    if orch is None:
        return None
    if hasattr(orch, "get_full_trace_async"):
        return await orch.get_full_trace_async(request_id)
    if hasattr(orch, "get_full_trace"):
        return orch.get_full_trace(request_id)
    return None


async def _orch_recent_traces(orch: Any, limit: int) -> List[Dict[str, Any]]:
    if orch is None:
        return []
    if hasattr(orch, "get_recent_full_traces_async"):
        return await orch.get_recent_full_traces_async(limit)
    if hasattr(orch, "get_recent_full_traces"):
        return orch.get_recent_full_traces(limit)
    return []


async def _query_observability_traces(
    source: Literal["online", "eval", "all"],
    *,
    request_id: Optional[str] = None,
    limit: int = 20,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")

    targets = (
        [_orchestrator]
        if source == "online"
        else [_eval_orchestrator]
        if source == "eval"
        else [_orchestrator, _eval_orchestrator]
    )
    if request_id:
        for orch in targets:
            found = await _orch_get_trace(orch, request_id)
            if found is not None:
                return found, [found]
        return None, []

    merged: List[Dict[str, Any]] = []
    seen = set()
    for orch in targets:
        for item in await _orch_recent_traces(orch, limit):
            rid = item.get("request_id") or item.get("trace_id")
            if rid and rid in seen:
                continue
            if rid:
                seen.add(rid)
            merged.append(item)
    if source == "all":
        merged.sort(key=lambda r: r.get("started_at") or "", reverse=True)
    return None, merged[:limit]


@app.get("/trace/full", tags=["Observability"])
async def get_full_traces(
    request_id: Optional[str] = Query(default=None),
    limit: int = Query(default=20, ge=1, le=200),
    source: Literal["online", "eval", "all"] = Query(default="online"),
    include_tree: bool = Query(default=False),
):
    """查看完整嵌套 Trace JSON（默认仅返回平铺 spans + documents 文档池，按需附带 span_tree）。"""
    from monitor.tracing import attach_span_tree

    single, items = await _query_observability_traces(source, request_id=request_id, limit=limit)
    if request_id:
        payload = attach_span_tree(single) if (single is not None and include_tree) else (single or {})
        return {
            "request_id": request_id,
            "source": source,
            "found": single is not None,
            "trace": payload,
        }
    out_items = [attach_span_tree(item) for item in items] if include_tree else items
    return {"source": source, "count": len(out_items), "items": out_items}


@app.get("/dashboard", response_class=HTMLResponse, tags=["Observability"])
async def observability_dashboard(
    request_id: Optional[str] = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    source: Literal["online", "eval", "all"] = Query(default="online"),
):
    """在线白皮书风 Trace 瀑布流可视化观测大屏（支持线上 / 评测切换）。"""
    from evaluation.dashboard import render_dashboard_html

    _, traces = await _query_observability_traces(source, request_id=request_id, limit=limit)
    html = render_dashboard_html(
        traces,
        title="EchoMind · 可观测性 Trace 瀑布流大屏",
        mode="online",
        api_endpoint="/trace/full",
        source=source,
    )
    return HTMLResponse(content=html)


def _load_latest_rag_report(report_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    path = pathlib.Path(report_path or os.getenv("EVAL_RAG_REPORT_PATH", "./data/eval/rag_reports/latest.json"))
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as ex:
        logger.warning("读取 RAG 评测报告失败 (%s): %s", path, ex)
        return None


@app.get("/eval/rag/latest", tags=["Observability"])
async def get_latest_rag_eval_report():
    """读取最新一份独立 RAG 三阶段评测报告 JSON（供 /dashboard/rag 实时刷新）。"""
    report = _load_latest_rag_report()
    return {"available": report is not None, "report": report}


@app.get("/dashboard/rag", response_class=HTMLResponse, tags=["Observability"])
async def rag_evaluation_dashboard():
    """在线白皮书风 RAG 三阶段评测与 Stage 3 三方重排选型大屏（Step 2 第 2 期）。"""
    from evaluation.rag_dashboard import render_rag_dashboard_html

    report = _load_latest_rag_report()
    html = render_rag_dashboard_html(
        report,
        title="EchoMind · RAG 三阶段评测与重排选型白皮书",
        mode="online",
        api_endpoint="/eval/rag/latest",
    )
    return HTMLResponse(content=html)


def _load_json_file_optional(path_str: str) -> Optional[Dict[str, Any]]:
    path = pathlib.Path(path_str)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as ex:
        logger.warning("读取评测/校准 JSON 失败 (%s): %s", path, ex)
        return None


@app.get("/eval/e2e/latest", tags=["Observability"])
async def get_latest_e2e_eval_report():
    """读取最新一份端到端 Judge v2 评测报告与人机校准报告 JSON（供 /dashboard/eval 实时刷新）。"""
    report = _load_json_file_optional(
        os.getenv("EVAL_E2E_REPORT_PATH", "./data/eval/e2e_reports/latest.json")
    )
    calibration = _load_json_file_optional(
        os.getenv("EVAL_CALIBRATION_REPORT_PATH", "./data/eval/calibration/latest_calibration.json")
    )
    return {
        "available": report is not None,
        "report": report,
        "calibration": calibration,
    }


@app.get("/dashboard/eval", response_class=HTMLResponse, tags=["Observability"])
async def e2e_evaluation_dashboard():
    """在线白皮书风端到端 Judge v2 评测与人机校准大屏（Step 3 第 3 期）。"""
    from evaluation.eval_dashboard import render_eval_dashboard_html

    report = _load_json_file_optional(
        os.getenv("EVAL_E2E_REPORT_PATH", "./data/eval/e2e_reports/latest.json")
    )
    calibration = _load_json_file_optional(
        os.getenv("EVAL_CALIBRATION_REPORT_PATH", "./data/eval/calibration/latest_calibration.json")
    )
    html = render_eval_dashboard_html(
        report,
        calibration=calibration,
        mode="online",
        api_endpoint="/eval/e2e/latest",
    )
    return HTMLResponse(content=html)


@app.get("/eval/ablation/latest", tags=["Observability"])
async def get_latest_ablation_report():
    """读取最新一份 Step 4 Before vs After 消融实验报告 JSON（供 /dashboard/ablation 实时刷新）。"""
    report = _load_json_file_optional(
        os.getenv("EVAL_ABLATION_REPORT_PATH", "./data/eval/ablation_reports/latest.json")
    )
    return {"available": report is not None, "report": report}


@app.get("/dashboard/ablation", response_class=HTMLResponse, tags=["Observability"])
async def ablation_evaluation_dashboard():
    """在线白皮书风 Step 4 RAG 优化 Before vs After 对比报告大屏（第 4 期）。"""
    from evaluation.ablation_dashboard import render_ablation_dashboard_html

    report = _load_json_file_optional(
        os.getenv("EVAL_ABLATION_REPORT_PATH", "./data/eval/ablation_reports/latest.json")
    )
    html = render_ablation_dashboard_html(
        report,
        mode="online",
        api_endpoint="/eval/ablation/latest",
    )
    return HTMLResponse(content=html)


@app.get("/metrics")
async def prometheus_metrics():
    """Prometheus 指标入口。"""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/search")
async def search(query: str = Query(min_length=1, max_length=2000), top_k: int = Query(default=5, ge=1, le=20)):
    """
    演示检索优化链路：查询改写 → 并行召回 → 重排 → Top-K。
    展示 MCP 工具调用的核心亮点。
    """
    if _tool_manager is None:
        raise HTTPException(503, "服务未就绪")
    result = await _tool_manager.search_with_rewrite("knowledge_search", query, top_k=top_k)
    return {"query": query, "results": result.data, "reranked": result.reranked}


class DocInput(BaseModel):
    """单篇文档输入。"""
    title:   str
    content: str
    document_id: Optional[str] = None
    topic: Optional[Literal["general", "training", "nutrition"]] = None


class BatchDocInput(BaseModel):
    """批量文档导入请求体。"""
    documents: List[DocInput]


class EvalIntentInput(BaseModel):
    """意图识别评测用例。"""
    message: str
    expected_intent: str
    context: Optional[Dict[str, Any]] = None


class EvalDialogInput(BaseModel):
    """对话质量评测用例。question 单轮，turns 多轮。"""
    question: Optional[str] = None
    reference_answer: Optional[str] = Field(default=None, max_length=12000)
    evidence: Optional[str] = Field(default=None, max_length=20000)
    turns: Optional[List[str]] = Field(default=None, max_length=50)
    user_id: Optional[str] = None
    conv_id: Optional[str] = None
    expected_agent: Optional[Literal["general", "training", "nutrition", "escalation"]] = None
    expected_intent: Optional[str] = None
    required_tools: List[str] = Field(default_factory=list, max_length=20)
    expected_entities: Dict[str, List[str]] = Field(default_factory=dict)


class EvalRunInput(BaseModel):
    """评测请求。为空时使用内置默认用例。"""
    intent_cases: Optional[List[EvalIntentInput]] = Field(default=None, max_length=200)
    dialog_cases: Optional[List[EvalDialogInput]] = Field(default=None, max_length=100)


@app.post("/knowledge/add", tags=["知识库"])
async def add_knowledge(body: BatchDocInput):
    """
    批量导入文档到知识库。

    文档会按当前 `RAG_CHUNKING_STRATEGY`（默认 `parent_child` 无冗余父子分块）自动切片，
    并按 `RAG_EMBEDDING_PROVIDER`（默认 `BAAI/bge-m3` 1024 维）自动向量化后存入 ChromaDB。

    示例请求体：
    ```json
    {
      "documents": [
        {"title": "身体活动", "topic": "general", "content": "身体活动的范围...适用条件和来源..."},
        {"title": "训练术语", "topic": "training", "content": "组与次数的含义...适用条件和来源..."}
      ]
    }
    ```
    """
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is None:
        raise HTTPException(503, "知识库未初始化")
    kb = tool.handler.__self__
    try:
        count = await kb.add_documents_async([d.model_dump(exclude_none=True) for d in body.documents])
    except ValueError as ex:
        raise HTTPException(400, str(ex)) from ex
    finally:
        _tool_manager.invalidate_cache("knowledge_search")
        if _eval_tool_manager is not None:
            _eval_tool_manager.invalidate_cache("knowledge_search")
    total = await kb.doc_count_async()
    return {"message": f"成功导入 {count} 个文档片段", "added_chunks": count, "total_chunks": total}


@app.post("/knowledge/upload", tags=["知识库"])
async def upload_knowledge(
    file: UploadFile = File(...),
    topic: Optional[str] = Form(default=None),
):
    """
    上传文件导入知识库（按当前 `RAG_CHUNKING_STRATEGY` 自动切片与向量化）。

    支持格式：
    - `.txt` / `.md`：整个文件作为一篇文档，文件名作为标题；建议通过表单字段 `topic` 指定 `general` / `training` / `nutrition` 以便专业 Agent 按主题检索
    - `.json`：JSON 数组格式 `[{"title": "...", "content": "...", "topic": "training"}, ...]`；条目未填 `topic` 时可由表单 `topic` 补齐

    文件大小限制：10MB
    """
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is None:
        raise HTTPException(503, "知识库未初始化")
    kb = tool.handler.__self__

    norm_topic = topic.strip().lower() if isinstance(topic, str) and topic.strip() else None
    if norm_topic is not None and norm_topic not in {"general", "training", "nutrition"}:
        raise HTTPException(400, "topic 必须是 general、training 或 nutrition")

    filename = file.filename or "unknown"
    if pathlib.Path(filename).suffix.lower() not in {".txt", ".md", ".json"}:
        raise HTTPException(400, "仅支持 .txt、.md、.json 文件")
    content = await file.read(10 * 1024 * 1024 + 1)
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(413, "文件大小超过 10MB 限制")

    text = content.decode("utf-8", errors="ignore")
    filename = file.filename or "unknown"

    if filename.lower().endswith(".json"):
        import json as _json
        try:
            docs = _json.loads(text)
            if not isinstance(docs, list):
                raise HTTPException(400, "JSON 文件应为数组格式: [{title, content}, ...]")
        except _json.JSONDecodeError as e:
            raise HTTPException(400, f"JSON 解析失败: {e}")
        if norm_topic is not None:
            docs = [
                ({**doc, "topic": norm_topic} if isinstance(doc, dict) and not doc.get("topic") else doc)
                for doc in docs
            ]
    else:
        # txt / md：整个文件作为一篇文档
        title = filename.rsplit(".", 1)[0] if "." in filename else filename
        doc_item: Dict[str, Any] = {"title": title, "content": text}
        if norm_topic is not None:
            doc_item["topic"] = norm_topic
        docs = [doc_item]

    try:
        validated = [DocInput.model_validate(doc).model_dump(exclude_none=True) for doc in docs]
        count = await kb.add_documents_async(validated)
    except ValueError as ex:
        raise HTTPException(400, "文档格式不正确：需要非空 title、content、可选 document_id 与合法 topic") from ex
    finally:
        _tool_manager.invalidate_cache("knowledge_search")
        if _eval_tool_manager is not None:
            _eval_tool_manager.invalidate_cache("knowledge_search")
    total = await kb.doc_count_async()
    return {
        "message": f"文件 {filename} 导入成功",
        "topic": norm_topic,
        "added_chunks": count,
        "total_chunks": total,
    }


@app.get("/knowledge/stats", tags=["知识库"])
async def knowledge_stats():
    """查看知识库统计信息（文档片段总数）。"""
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is None:
        raise HTTPException(503, "知识库未初始化")
    kb = tool.handler.__self__
    return {"total_chunks": await kb.doc_count_async()}


@app.post("/eval/run", status_code=202)
async def run_eval(body: Optional[EvalRunInput] = None):
    if _evaluator is None:
        raise HTTPException(503, "服务未就绪")
    snapshot = body.model_copy(deep=True) if body else None
    try:
        return _eval_jobs.submit(lambda progress: _execute_eval(snapshot, progress))
    except RuntimeError as ex:
        raise HTTPException(429, str(ex)) from ex


@app.get("/eval/jobs/{job_id}")
async def get_eval_job(job_id: str):
    job = _eval_jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "评测任务不存在或已过期；服务重启后需要重新提交")
    return job


async def _execute_eval(body: Optional[EvalRunInput] = None, progress=None):
    """运行内置评测用例，返回评测报告。"""
    if _evaluator is None:
        raise HTTPException(503, "服务未就绪")
    from evaluation.evaluator import DEFAULT_DIALOG_CASES, DEFAULT_INTENT_CASES, IntentTestCase

    if body and body.intent_cases is not None:
        intent_cases = [
            IntentTestCase(
                message=c.message,
                expected_intent=c.expected_intent,
                context=c.context,
            )
            for c in body.intent_cases
        ]
    else:
        intent_cases = DEFAULT_INTENT_CASES

    if body and body.dialog_cases is not None:
        dialog_cases = [
            c.model_dump(exclude_none=True)
            for c in body.dialog_cases
        ]
    else:
        dialog_cases = DEFAULT_DIALOG_CASES

    report = await _evaluator.run(
        intent_cases=intent_cases,
        dialog_cases=dialog_cases,
        progress=progress,
    )
    return {
        "pass_rate":       report.pass_rate,
        "scope":           "orchestrator",
        "status":          report.status,
        "suite_id":        report.suite_id,
        "regression_note": report.regression_note,
        "valid_total":     report.valid_total,
        "evaluation_errors": report.evaluation_errors,
        "total":           report.total,
        "passed":          report.passed,
        "avg_scores":      report.avg_scores,
        "regressions":     report.regressions,
        "recommendations": report.recommendations,
        "results": [
            {
                "test_id": r.test_id,
                "passed": r.passed,
                "scores": r.scores,
                "detail": r.detail,
                "metadata": r.metadata,
            }
            for r in report.results
        ],
    }


class MCPCallInput(BaseModel):
    name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


@app.get("/integrations/embedding", tags=["Embedding"])
async def embedding_status():
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    intent_status = dict(_orchestrator._intent_recognizer._embedding.status())
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is not None and hasattr(tool.handler, "__self__") and hasattr(tool.handler.__self__, "embedding_status"):
        intent_status["rag_knowledge_base"] = tool.handler.__self__.embedding_status()
    return intent_status


@app.get("/integrations/mcp", tags=["MCP"])
async def mcp_status():
    """查看外部标准 MCP 连接状态和已发现的白名单工具。"""
    if _mcp_client is None:
        raise HTTPException(503, "MCP 尚未初始化")
    return _mcp_client.summary()


@app.post("/integrations/mcp/call", tags=["MCP"])
async def mcp_call(body: MCPCallInput):
    """调试已配置的外部 MCP 工具，无需先调用 LLM。"""
    if _mcp_client is None or _tool_manager is None:
        raise HTTPException(503, "MCP 尚未初始化")
    if not _mcp_client.owns_tool(body.name):
        raise HTTPException(404, "MCP 工具未连接或未在配置白名单中")
    result = await _tool_manager.call(body.name, body.arguments)
    return {"success": result.success, "data": result.data, "error": result.error,
            "cached": result.cached, "latency_ms": round(result.latency_ms, 1)}


app.mount("/mcp", standard_mcp_app)


# ── 交互式 CLI ────────────────────────────────────────────────────────────────
async def _cli():
    print(BANNER)
    print("FitQNA CLI — 输入 quit 退出\n")

    from agents.agent_orchestrator import AgentOrchestrator, Request
    from memory.conversation_memory import MemoryManager, MsgRole
    from core.skill_loader import SkillManager

    cfg = _anthropic_cfg()
    skill_manager = SkillManager(
        root_dir=os.getenv("ECHOMIND_SKILLS_DIR", str(pathlib.Path(_ROOT) / "skills")),
        max_prompt_chars=int(os.getenv("ECHOMIND_SKILLS_MAX_PROMPT_CHARS", "5000")),
    )
    skill_manager.load()
    from monitor.tracing import TraceStore, default_trace_path

    orch = AgentOrchestrator(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        skill_manager=skill_manager,
        trace_store=TraceStore(path=default_trace_path("online")),
        trace_source="cli",
    )
    mem  = MemoryManager(
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        chroma_host=os.getenv("CHROMA_HOST", "localhost"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/tmp/chroma"),
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    from tooling.tool_manager import MCPToolManager, Tool
    from tooling.knowledge_base import KnowledgeBase
    from tooling.mcp_client import StandardMCPClient, load_servers
    from agents.tools import build_shared_rag_tools, build_fitness_tools
    manager = MCPToolManager(**cfg)
    kb = KnowledgeBase(chroma_host=os.getenv("CHROMA_HOST", "localhost"),
                       chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
                       chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/tmp/chroma"))
    manager.register(Tool(name="knowledge_search", description="本地知识库检索",
                          handler=kb.search_handler, schema={"type":"object", "properties":{
                              "query":{"type":"string"}, "top_k":{"type":"integer", "minimum":1,"maximum":20},
                              "topic":{"type":"string","enum":["general","training","nutrition"]}},
                              "required":["query"]}, cache_ttl=300, supports_rerank=True))
    bridge = None
    def refresh():
        tools = build_shared_rag_tools(manager)
        tools.update(build_fitness_tools(manager))
        if bridge is not None:
            tools.update(bridge.agent_tools())
        orch.set_shared_tools(tools)
    path = pathlib.Path(os.getenv("MCP_SERVERS_CONFIG", str(pathlib.Path(_ROOT) / "config/mcp_servers.json")))
    enabled = os.getenv("MCP_EXTERNAL_ENABLED", "true").lower() in {"1", "true", "yes"}
    bridge = StandardMCPClient(manager, load_servers(path) if enabled else [], refresh)
    refresh()
    await bridge.start()

    user_id, conv_id = "cli_user", str(uuid.uuid4())

    try:
        while True:
            try:
                msg = (await asyncio.to_thread(input, "你: ")).strip()
            except (EOFError, KeyboardInterrupt):
                print("\n再见 ʕ•ᴥ•ʔ")
                break
            if not msg or msg.lower() in ("quit", "exit", "退出"):
                print("再见 ʕ•ᴥ•ʔ")
                break

            ctx = await mem.get_context(user_id, conv_id, query=msg)
            history = [
                {"role": m.role.value, "content": m.content}
                for m in ctx.recent_messages[-5:]
            ] if ctx.recent_messages else None
            req = Request(message=msg, user_id=user_id, conv_id=conv_id, context=ctx.to_prompt_text(), history=history)
            result = await orch.run(req)

            await mem.add_message(user_id, conv_id, MsgRole.USER, msg)
            await mem.add_message(user_id, conv_id, MsgRole.ASSISTANT, result.response)

            print(f"\nFitQNA [{result.agent_type.value}]: {result.response}\n")
    finally:
        await bridge.close()
        await manager._client.close()
        await mem.close()


if __name__ == "__main__":
    if "--cli" in sys.argv:
        asyncio.run(_cli())
    else:
        uvicorn.run(
            "api.main:app",
            host=os.getenv("API_HOST", "0.0.0.0"),
            port=int(os.getenv("API_PORT", "8000")),
            reload=os.getenv("APP_ENV") == "development",
        )
