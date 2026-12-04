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

严守医疗诊断、术后康复与防虚构红线；不提供旧客服业务操作。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, TYPE_CHECKING, Union, Tuple

from core.citations import RetrievedSource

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
        documents = result.data if result.success else []
        return {
            "success": bool(getattr(result, "success", False)),
            "query": query, "topic": topic, "top_k": top_k,
            "results": documents,
            "retrieved_sources": [
                source for doc in (documents or []) if isinstance(doc, dict)
                if (source := RetrievedSource.from_document(doc)) is not None
            ],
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
            "suggest_required_fields", "澄清知识方向、缺少的名称或制定参考方案所需的基本条件。",
            {}, suggest_required_fields),
    }


def escalation_tools() -> Dict[str, AgentToolSpec]:
    return {"create_handoff_summary": make_tool(
        "create_handoff_summary", "生成交接摘要，不创建真实工单或人工队列。",
        {"reason": {"type": "string"}}, create_handoff_summary)}


def build_fitness_tools(tool_manager: Any) -> Dict[str, AgentToolSpec]:
    """复用本地工具定义；task_id 仅用于将调用关联到当前请求子任务。"""
    import copy
    from tooling.fitness import TOOL_DEFINITIONS, register_fitness_tools
    if tool_manager is None:
        return {}
    register_fitness_tools(tool_manager)
    tools = {}
    for name, (_, description, _, schema) in TOOL_DEFINITIONS.items():
        agent_schema = copy.deepcopy(schema)
        agent_schema["properties"]["task_id"] = {"type": "string", "minLength": 1}
        agent_schema["required"].append("task_id")

        async def handler(req, args, name=name):
            task_id = args["task_id"]
            tasks = req.analysis.questions if req.analysis else ()
            if not any(q.task_id == task_id and q.calculation_tool == name and not q.needs_clarification for q in tasks):
                return {"success": False, "error": "计算必须对应本轮明确且参数齐全的任务", "source": "local_calculation"}
            calculated = await tool_manager.call(name, {key: value for key, value in args.items() if key != "task_id"}, use_cache=False)
            return {"success": calculated.success, "data": calculated.data if calculated.success else None,
                    "error": calculated.error or "", "source": "local_calculation"}

        tools[name] = AgentToolSpec(name, description, agent_schema, handler,
                                    allowed_agents=("general", "training", "nutrition"))
    return tools


def successful_calculations(traces):
    return {(t.get("task_id"), t.get("tool_name")) for t in traces
            if t.get("source") == "local_calculation" and t.get("success") is True
            and t.get("result_success") is True and t.get("task_id")}


def missing_calculations(analysis, traces):
    completed = successful_calculations(traces)
    return [q for q in (analysis.questions if analysis else ())
            if q.calculation_tool and not q.needs_clarification
            and (q.task_id, q.calculation_tool) not in completed]


def calculation_summary(traces):
    """结果数字直接来自函数，模型只补充解释；重复调用同一任务采用最后一次成功结果。"""
    labels = {"calculate_bmi": "BMI", "estimate_body_fat": "体脂率",
              "calculate_waist_height_ratio": "腰高比", "calculate_waist_hip_ratio": "腰臀比",
              "calculate_training_volume": "外部负重训练量", "calculate_pace": "平均配速",
              "convert_nutrition_label": "营养标签换算", "calculate_macro_energy": "营养素对应能量"}
    completed = {}
    for trace in traces:
        if (trace.get("task_id"), trace.get("tool_name")) in successful_calculations([trace]):
            completed[trace["task_id"]] = trace
    lines = []
    nutrient_labels = {"energy_kcal": "能量(kcal)", "energy_kj": "能量(kJ)", "protein_g": "蛋白质(g)",
                       "fat_g": "脂肪(g)", "carbohydrate_g": "碳水化合物(g)", "sodium_mg": "钠(mg)"}
    for task_id, trace in sorted(completed.items(), key=lambda item: int(item[0].removeprefix("calc_"))):
        data = trace.get("calculation_result") or {}
        label = labels[trace["tool_name"]]
        if "value" in data:
            text = f"{label}：{data['value']} {data['unit']}"
            if "speed_kmh" in data:
                text += f"；平均速度：{data['speed_kmh']} km/h"
        else:
            text = f"{label}（{data.get('portion')} {data.get('portion_unit')}）：" + "；".join(
                f"{nutrient_labels[key]}：{value}" for key, value in data.get("nutrients", {}).items())
        if data.get("is_estimate"):
            method = {"deurenberg_1991_adult": "Deurenberg成人公式", "general_4_9_4": "常规4/9/4系数"}.get(data.get("method"), data.get("method"))
            text += f"（估算，方法：{method}）"
        lines.append(f"第{task_id.removeprefix('calc_')}项 {text}")
        if data.get("limitations"):
            lines.append(data["limitations"])
    return "\n".join(lines)
