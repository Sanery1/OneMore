"""Agent 工具定义与实现。

所有 Agent 工具集中在这里，编排器只负责：
  1. 根据 Agent 类型暴露工具白名单
  2. 执行 LLM 返回的 tool_use
  3. 将工具结果回传给 LLM

工具本身保持确定性、可测试，并明确区分：
  - 当前请求分析
  - 健身主题内的必要澄清
  - 人工升级摘要
  - 共享知识库 RAG

不提供个人计划、摄入估算或旧客服业务操作。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, TYPE_CHECKING, Union, Tuple

if TYPE_CHECKING:
    from agents.agent_orchestrator import Request


AgentToolHandler = Callable[["Request", Dict[str, Any]], Union[Any, Awaitable[Any]]]


@dataclass(frozen=True)
class AgentToolSpec:
    """Agent 可见工具的定义和执行函数。"""

    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: AgentToolHandler
    allowed_agents: Optional[Tuple[str, ...]] = None
    retry_safe: bool = True


def make_tool(
    name: str,
    description: str,
    properties: Dict[str, Any],
    handler: AgentToolHandler,
    required: Optional[List[str]] = None,
) -> AgentToolSpec:
    """创建带 JSON Schema 的 Agent 工具。"""
    return AgentToolSpec(
        name=name,
        description=description,
        input_schema={
            "type": "object",
            "properties": properties,
            "required": required or [],
            "additionalProperties": False,
        },
        handler=handler,
    )



def inspect_request_context(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """只读当前请求已知背景，不补推个人健康档案。"""
    return {
        "intent": req.intent.value if req.intent else None,
        "intent_group": req.intent_group,
        "urgency": req.urgency.name if req.urgency else None,
        "intent_confidence": round(req.intent_confidence, 4),
        "entities": req.entities or {},
        "context_available": bool(req.context),
        "requested_focus": str(args.get("focus", "general"))[:40],
    }


def suggest_required_fields(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    topic = getattr(req, "knowledge_topic", None) or req.intent_group
    known = req.entities or {}
    if topic == "training" and not known.get("exercise_name"):
        fields = ["想了解的训练知识或动作名称"]
    elif topic == "nutrition" and not (known.get("supplement_name") or known.get("food_name")):
        fields = ["想了解的营养主题、食物或补剂名称"]
    elif req.intent is None or req.intent.value == "other":
        fields = ["想先了解训练、运动营养还是日常活动知识"]
    else:
        fields = []
    return {"intent": req.intent.value if req.intent else "other",
            "required_fields": fields, "known_entities": known}


def create_handoff_summary(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "request_id": req.request_id,
        "reason": str(args.get("reason", "需要人工核验"))[:120],
        "intent": req.intent.value if req.intent else "unknown",
        "urgency": req.urgency.name if req.urgency else "UNKNOWN",
        "entities": req.entities or {},
        "sensitive_data_required": False,
    }


def build_shared_rag_tools(tool_manager: Any) -> Dict[str, AgentToolSpec]:
    """共享原RAG执行器，检索主题由当前专业任务约束，不设置shared资料主题。"""
    async def search_knowledge_base(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
        query = str(args.get("query") or req.message or "").strip()
        top_k = args.get("top_k", 5)
        topic = getattr(req, "knowledge_topic", None) or (
            req.intent_group if req.intent_group in {"training", "nutrition"} else "general")
        if args.get("topic", topic) != topic:
            return {"success": False, "error": "检索主题必须与当前专业任务一致", "results": []}
        if not query:
            return {"success": False, "error": "query 不能为空", "results": []}
        if tool_manager is None:
            return {"success": False, "error": "知识检索服务未初始化", "results": []}
        result = await tool_manager.search_with_rewrite(
            "knowledge_search", query, top_k=top_k, topic=topic)
        return {
            "success": bool(getattr(result, "success", False)),
            "query": query, "topic": topic, "top_k": top_k,
            "results": result.data if getattr(result, "success", False) else [],
            "error": getattr(result, "error", "") or "",
            "reranked": bool(getattr(result, "reranked", False)),
        }

    return {"search_knowledge_base": make_tool(
        "search_knowledge_base", "检索当前专业主题的健身知识，返回真实资料片段、来源与限制。",
        {"query": {"type": "string", "minLength": 1, "maxLength": 2000},
         "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
         "topic": {"type": "string", "enum": ["general", "training", "nutrition"]}},
        search_knowledge_base, required=["query"])}


def general_tools() -> Dict[str, AgentToolSpec]:
    return {
        "inspect_request_context": make_tool(
            "inspect_request_context", "查看当前请求已有背景，不查询外部业务系统。",
            {"focus": {"type": "string"}}, inspect_request_context),
        "suggest_required_fields": make_tool(
            "suggest_required_fields", "只澄清知识方向或缺少的名称，不为个人摄入估算收集身体指标。",
            {}, suggest_required_fields),
    }


def escalation_tools() -> Dict[str, AgentToolSpec]:
    return {"create_handoff_summary": make_tool(
        "create_handoff_summary", "生成交接摘要，不创建真实工单或人工队列。",
        {"reason": {"type": "string"}}, create_handoff_summary)}
