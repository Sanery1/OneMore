"""
RAG Query 改写共享模块（Step 4 实验 F：三视角异构 Query 改写 + 4 路互补召回）。

支持两种策略（通过 `RAG_REWRITE_STRATEGY=heterogeneous|legacy` 切换）：
  1. `heterogeneous`（Step 4 默认）：一次 LLM 调用产出 3 个明确分工的互补视角，
     连同原始 Query 共组成 **4 路异构召回**：
       - `original`    : 原始 Query（保留原意保底，防止改写跑偏）
       - `terminology` : 专业术语 / 书面化改写（口语转教材术语与标准英文名，弥合词汇鸿沟）
       - `hyde`        : 假设性答案改写（短陈述式教材答案，弥合“疑问句 vs 陈述句正文”语义偏移；
                         仅用于 Stage 2 召回，Stage 3 精排严格以原始 Query 校验）
       - `step_back`   : 上位抽象改写（提炼上位概念与章节主题，提升长文档章节级召回）
  2. `legacy`（Step 2 基线）：原“同质化改写 3 个角度”提示词，供实验 F 消融对照。
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import httpx

from core.llm_utils import extract_text_content

logger = logging.getLogger(__name__)

DEFAULT_REWRITE_STRATEGY = "heterogeneous"


@dataclass
class QueryRewriteResult:
    """标准化 Query 改写结果，透出子查询列表与视角标签，便于 Trace 与评测归因。"""

    original_query: str
    sub_queries: List[str]
    perspectives: Dict[str, str] = field(default_factory=dict)
    strategy: str = DEFAULT_REWRITE_STRATEGY
    raw_output: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    fallback_to_original: bool = False
    error: Optional[str] = None


def clean_utf8_text(text: Any) -> str:
    return str(text or "").encode("utf-8", errors="ignore").decode("utf-8")


def build_legacy_rewrite_prompt(query: str, n: int = 3) -> str:
    return clean_utf8_text(
        f"""将以下用户查询改写为 {n} 个不同角度的搜索子查询，用于检索知识库。
要求：围绕原问题实际要解释的知识，使用精简的定义、同义名称或常见描述检索；保留人物、否定、适用范围和主题。
涉及有明确英文名称的训练、营养或补剂术语时，至少一个子查询使用其准确的标准英文名称，可与中文并列；不确定时保留原称呼，不编造翻译。
不同角度不能偏离原问题；仅问概念时不扩展成病因诊断、危险因素、康复管理、个人计划或剂量请求。
原始查询: "{query}"
返回 JSON 数组，例如: ["子查询1", "子查询2", "子查询3"]"""
    )


def build_heterogeneous_rewrite_prompt(query: str) -> str:
    return clean_utf8_text(
        f"""你是一个健身与运动营养知识库检索专家。请针对用户原始问题，从 3 个明确分工的异构视角各生成 1 条检索文本，与原始问题形成 4 路互补召回。

严格约束：
1. 必须忠于原问题的主题、否定条件与适用边界，不编造事实或英文翻译；
2. 若原问题仅询问一般概念或机制，不要扩展成医疗诊断、术后康复处方、个人剂量或具体训练计划；
3. 3 个视角必须严格分工、避免同义重复：
   - `terminology`（专业术语/书面化改写）：将口语或模糊描述转化为教材级专业术语、解剖/生理/营养学术语，若存在公认标准英文名称或缩写（如 DOMS, ATP, GI, GL, RPE, 1RM 等）可附在后面，用于弥合口语与教材术语的词汇鸿沟。
   - `hyde`（假设性答案片段，40~90 字）：写一段像运动生理或健身营养教材正文的客观陈述句，假设它直接回答了原问题中的核心概念或机制，用于弥合“疑问句”与“知识库陈述句正文”的向量语义偏移。
   - `step_back`（上位抽象改写）：退一步提炼该问题所属的上位概念、核心原则或教材章节主题名称（例如把过细的局部现象抽象到所属关节结构、能量代谢系统或训练原理层面），提升长文档章节级召回率。

原始查询: "{query}"

只返回一个 JSON 对象，不要输出任何额外解释或 Markdown 代码块以外的废话：
{{
  "terminology": "...",
  "hyde": "...",
  "step_back": "..."
}}"""
    )


def _extract_json_value(raw: str) -> Any:
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(raw):
        if ch in "{[":
            try:
                parsed, _ = decoder.raw_decode(raw[idx:])
                if isinstance(parsed, (dict, list)):
                    return parsed
            except ValueError:
                continue
    raise ValueError("改写输出中未找到有效 JSON 对象或数组")


def parse_rewrite_output(
    raw: str,
    *,
    original_query: str,
    strategy: str = DEFAULT_REWRITE_STRATEGY,
    n: int = 3,
) -> Tuple[List[str], Dict[str, str]]:
    """解析 LLM 改写输出，返回去重后的 `(sub_queries, perspectives)`。"""
    parsed = _extract_json_value(raw)
    perspectives: Dict[str, str] = {"original": original_query}
    candidates: List[str] = []

    if isinstance(parsed, dict):
        for key in ("terminology", "hyde", "step_back"):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                cleaned = val.strip()[:2000]
                perspectives[key] = cleaned
                candidates.append(cleaned)
        # 兼容自定义键
        if not candidates:
            for val in parsed.values():
                if isinstance(val, str) and val.strip():
                    candidates.append(val.strip()[:2000])
    elif isinstance(parsed, list):
        keys = ("terminology", "hyde", "step_back")
        for idx, item in enumerate(parsed):
            if isinstance(item, str) and item.strip():
                cleaned = item.strip()[:2000]
                candidates.append(cleaned)
                if strategy == "heterogeneous" and idx < len(keys):
                    perspectives[keys[idx]] = cleaned

    if not candidates:
        raise ValueError("改写结果为空")

    limit = 3 if strategy == "heterogeneous" else max(1, n)
    sub_queries = list(dict.fromkeys([original_query, *candidates[:limit]]))
    return sub_queries, perspectives


def _extract_tokens_generic(resp: Any) -> Tuple[int, int]:
    if isinstance(resp, dict):
        usage = resp.get("usage") or {}
        in_tok = usage.get("input_tokens") or usage.get("prompt_tokens") or 0
        out_tok = usage.get("output_tokens") or usage.get("completion_tokens") or 0
        return int(in_tok), int(out_tok)
    usage = getattr(resp, "usage", None)
    if usage is None:
        return 0, 0
    in_tok = getattr(usage, "input_tokens", None) or getattr(usage, "prompt_tokens", 0) or 0
    out_tok = getattr(usage, "output_tokens", None) or getattr(usage, "completion_tokens", 0) or 0
    return int(in_tok), int(out_tok)


def _extract_anthropic_http_text(body: Dict[str, Any]) -> str:
    content = body.get("content")
    if isinstance(content, list):
        return "\n".join(
            str(block.get("text") or "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content or "")


def _extract_openai_http_text(body: Dict[str, Any]) -> str:
    choices = body.get("choices") or []
    msg = (choices[0].get("message") if choices and isinstance(choices[0], dict) else {}) or {}
    content = msg.get("content")
    if isinstance(content, list):
        return "".join(
            str(p.get("text", ""))
            for p in content
            if isinstance(p, dict) and p.get("type") in (None, "text", "output_text")
        )
    return str(content or "")


async def execute_query_rewrite(
    query: str,
    *,
    strategy: Optional[str] = None,
    n: int = 3,
    api_format: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    enable_thinking: Optional[bool] = None,
    max_tokens: Optional[int] = None,
    timeout_s: Optional[float] = None,
    anthropic_client: Any = None,
) -> QueryRewriteResult:
    """
    执行一次 Query 改写（同时兼容 Anthropic SDK / Anthropic HTTP / OpenAI HTTP）。
    在未安装 `anthropic` 包的环境中自动通过 httpx 直连 Anthropic `/v1/messages`。
    """
    eff_strategy = (
        (strategy if strategy is not None else os.getenv("RAG_REWRITE_STRATEGY", DEFAULT_REWRITE_STRATEGY))
        .strip()
        .lower()
        or DEFAULT_REWRITE_STRATEGY
    )
    if eff_strategy not in {"heterogeneous", "legacy"}:
        eff_strategy = DEFAULT_REWRITE_STRATEGY

    eff_format = (
        (api_format if api_format is not None else os.getenv("RAG_REWRITE_API_FORMAT", "anthropic"))
        .strip()
        .lower()
        or "anthropic"
    )
    eff_key = (
        api_key
        if api_key is not None
        else (os.getenv("RAG_REWRITE_API_KEY", "").strip() or os.getenv("ANTHROPIC_API_KEY", "").strip())
    )
    eff_base = (
        base_url
        if base_url is not None
        else (os.getenv("RAG_REWRITE_BASE_URL", "").strip() or os.getenv("ANTHROPIC_BASE_URL", "").strip())
    )
    eff_model = (
        model
        if model is not None
        else (os.getenv("RAG_REWRITE_MODEL", "").strip() or os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022").strip())
    )
    if enable_thinking is not None:
        eff_thinking = bool(enable_thinking)
    else:
        eff_thinking = os.getenv("RAG_REWRITE_ENABLE_THINKING", "false").strip().lower() in ("1", "true", "yes")
    eff_max_tokens = max(
        256,
        min(4096, int(max_tokens if max_tokens is not None else os.getenv("RAG_REWRITE_MAX_TOKENS", "1024"))),
    )
    eff_timeout = max(1.0, float(timeout_s if timeout_s is not None else os.getenv("RAG_REWRITE_TIMEOUT_S", "12")))

    prompt = (
        build_heterogeneous_rewrite_prompt(query)
        if eff_strategy == "heterogeneous"
        else build_legacy_rewrite_prompt(query, n=n)
    )

    try:
        raw = ""
        in_tok = 0
        out_tok = 0

        if eff_format == "openai":
            clean_base = eff_base.rstrip("/") or "https://api.openai.com/v1"
            url = clean_base if clean_base.endswith("/chat/completions") else f"{clean_base}/chat/completions"
            payload: Dict[str, Any] = {
                "model": eff_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": eff_max_tokens,
            }
            if not eff_thinking:
                payload["enable_thinking"] = False
            async with httpx.AsyncClient(follow_redirects=True) as client:
                http_resp = await client.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {eff_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=eff_timeout,
                )
            if http_resp.status_code >= 400:
                raise RuntimeError(f"Query 改写接口返回 HTTP {http_resp.status_code}")
            body = http_resp.json()
            in_tok, out_tok = _extract_tokens_generic(body)
            raw = _extract_openai_http_text(body)
        elif anthropic_client is not None:
            req_kwargs: Dict[str, Any] = {
                "model": eff_model,
                "max_tokens": eff_max_tokens,
                "temperature": 0.3,
                "messages": [{"role": "user", "content": prompt}],
            }
            if not eff_thinking:
                req_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
            resp = await asyncio.wait_for(anthropic_client.messages.create(**req_kwargs), timeout=eff_timeout)
            in_tok, out_tok = _extract_tokens_generic(resp)
            raw = extract_text_content(resp.content)
        else:
            clean_base = eff_base.rstrip("/") or "https://api.anthropic.com"
            url = clean_base if clean_base.endswith("/v1/messages") else f"{clean_base}/v1/messages"
            payload = {
                "model": eff_model,
                "max_tokens": eff_max_tokens,
                "temperature": 0.3,
                "messages": [{"role": "user", "content": prompt}],
            }
            if not eff_thinking:
                payload["thinking"] = {"type": "disabled"}
            async with httpx.AsyncClient(follow_redirects=True) as client:
                http_resp = await client.post(
                    url,
                    headers={
                        "x-api-key": eff_key,
                        "anthropic-version": "2023-06-01",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=eff_timeout,
                )
            if http_resp.status_code >= 400:
                raise RuntimeError(f"Query 改写 Anthropic HTTP {http_resp.status_code}")
            body = http_resp.json()
            in_tok, out_tok = _extract_tokens_generic(body)
            raw = _extract_anthropic_http_text(body)

        sub_queries, perspectives = parse_rewrite_output(
            raw, original_query=query, strategy=eff_strategy, n=n
        )
        return QueryRewriteResult(
            original_query=query,
            sub_queries=sub_queries,
            perspectives=perspectives,
            strategy=eff_strategy,
            raw_output=raw,
            input_tokens=in_tok,
            output_tokens=out_tok,
            fallback_to_original=False,
        )
    except Exception as ex:
        logger.warning("查询改写失败，退回原始查询: %s", ex)
        return QueryRewriteResult(
            original_query=query,
            sub_queries=[query],
            perspectives={"original": query},
            strategy=eff_strategy,
            fallback_to_original=True,
            error=f"{type(ex).__name__}: {ex}",
        )
