"""慢路径整理引擎：游标增量结构化摘要（防截断 + 5次全量重算消漂移）与主题情景卡片生成。"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from anthropic import AsyncAnthropic

from core.llm_utils import extract_text_content
from memory.models import (
    ConversationSummary,
    EpisodicMemory,
    MemorySettings,
    TurnRecord,
    new_id,
    utcnow,
)
from memory.policies import SUMMARY_MAX_INCREMENTAL_BEFORE_REBUILD
from memory.retrieval import EpisodeEmbedder

logger = logging.getLogger(__name__)

_SENSITIVE_HEALTH_RE = re.compile(r"(?:术后|手术|骨折|严重受伤|重伤|腰椎间盘|腰椎|膝盖|肩袖|跟腱|ACL|半月板)")
_SENSITIVE_METRIC_RE = re.compile(r"(?:\d{2,3}(?:\.\d+)?\s*(?:cm|厘米|kg|公斤|斤)|(?:身高|体重|腰围|臀围)\s*\d{2,3})")


def sanitize_text_by_settings(text: str, settings: MemorySettings) -> str:
    """用户关闭 health 或 body_metrics 开关时，对摘要/情景卡片过滤敏感片段，堵住隐私后门。"""
    out = text or ""
    if not settings.health:
        out = _SENSITIVE_HEALTH_RE.sub("[已隐藏健康信息]", out)
    if not settings.body_metrics:
        out = _SENSITIVE_METRIC_RE.sub("[已隐藏身体指标]", out)
    return out


def _parse_json_object(raw: str) -> Optional[Dict[str, Any]]:
    text = (raw or "").strip()
    start, end = text.find("{"), text.rfind("}") + 1
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end])
        return data if isinstance(data, dict) else None
    except Exception:
        return None


class MemoryConsolidator:
    """记忆侧唯一调用 LLM（便宜模型 MEMORY_MODEL）的组件。"""

    SUMMARY_MAX_CHARS = 350

    def __init__(
        self,
        *,
        client: Optional[AsyncAnthropic] = None,
        api_key: str = "",
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        embedder: Optional[EpisodeEmbedder] = None,
    ) -> None:
        self._model = (
            model
            or os.getenv("MEMORY_MODEL", "").strip()
            or os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022").strip()
        )
        if client is not None:
            self._client = client
        elif api_key:
            kwargs: Dict[str, Any] = {"api_key": api_key}
            if base_url:
                kwargs["base_url"] = base_url
            self._client = AsyncAnthropic(**kwargs)
        else:
            self._client = None
        self._embedder = embedder or EpisodeEmbedder()

    async def summarize_turns(
        self,
        *,
        user_id: str,
        conv_id: str,
        old_summary: Optional[ConversationSummary],
        turns: List[TurnRecord],
        settings: MemorySettings,
        full_rebuild: bool = False,
    ) -> Optional[ConversationSummary]:
        """
        单次增量生成结构化 JSON 摘要（防截断 + 防累积漂移）：
          - 严格校验合法 JSON 与 stop_reason != 'max_tokens'，失败返回 None 保留旧摘要；
          - incremental_count 达到阈值时调用方传入全部原文做全量重算（full_rebuild=True），计数归零。
        """
        if not turns:
            return old_summary
        upto = turns[-1].turn_seq
        inc_count = 0 if full_rebuild else ((old_summary.incremental_count + 1) if old_summary else 1)

        if self._client is None:
            # 无 LLM 客户端时的确定性规则摘要兜底（用于离线单测）
            return self._deterministic_summary(user_id, conv_id, old_summary, turns, settings, upto, inc_count, full_rebuild)

        old_json = (
            json.dumps(old_summary.to_content_dict(), ensure_ascii=False)
            if (old_summary and not full_rebuild)
            else "{}"
        )
        dialogue_lines = []
        for t in turns:
            u_text = sanitize_text_by_settings(t.user_msg, settings)
            a_text = sanitize_text_by_settings(t.assistant_msg, settings)
            dialogue_lines.append(f"第{t.turn_seq}轮[{t.subject_id}] 用户: {u_text}\n助手: {a_text[:240]}")
        dialogue = "\n".join(dialogue_lines)

        prompt = (
            f"你是健身对话结构化摘要器。请合并旧摘要与新增轮次，输出严格 JSON（总长度不超过 {self.SUMMARY_MAX_CHARS} 字）。\n"
            "要求：\n"
            "1. 保留最近的明确纠正和否定，区分本人与代问者；\n"
            "2. 不把伤情自述、问题或模型建议写成医学诊断结论；\n"
            "3. 只输出 JSON，不要任何解释。\n"
            '返回格式：{"topics": ["..."], "answered_questions": ["..."], "decisions": ["..."], "open_questions": ["..."]}\n\n'
            f"旧摘要：{old_json}\n\n新增轮次：\n{dialogue}"
        )
        try:
            resp = await asyncio.wait_for(
                self._client.messages.create(
                    model=self._model,
                    max_tokens=512,
                    temperature=0.0,
                    messages=[{"role": "user", "content": prompt}],
                ),
                timeout=20.0,
            )
            if getattr(resp, "stop_reason", None) == "max_tokens":
                logger.warning("结构化摘要被 max_tokens 截断，放弃覆盖旧摘要")
                return None
            raw = extract_text_content(resp.content)
            parsed = _parse_json_object(raw)
            if parsed is None:
                logger.warning("结构化摘要 JSON 解析失败，放弃覆盖旧摘要")
                return None
            # 校验核心槽位类型并清洗敏感词
            cleaned: Dict[str, List[str]] = {}
            for k in ("topics", "answered_questions", "decisions", "open_questions"):
                vals = parsed.get(k)
                if not isinstance(vals, list):
                    vals = []
                cleaned[k] = [sanitize_text_by_settings(str(x).strip(), settings)[:80] for x in vals if str(x).strip()][:5]
            return ConversationSummary.from_content(conv_id, user_id, upto, cleaned, incremental_count=inc_count)
        except Exception as ex:
            logger.warning("生成结构化摘要失败: %s", type(ex).__name__)
            return None

    async def build_episode(
        self,
        *,
        user_id: str,
        conv_id: str,
        turns: List[TurnRecord],
        settings: MemorySettings,
    ) -> Optional[EpisodicMemory]:
        """将本人（self）纯单主体对话提炼为主题情景卡片并生成 1024 维 BGE-M3 向量。"""
        # 严格过滤：仅本人纯单主体轮次才沉淀为可跨会话召回卡片
        self_turns = [t for t in turns if t.subject_id == "self" and t.subjects_involved == ["self"]]
        if not self_turns:
            return None
        source_range = f"{self_turns[0].turn_seq}-{self_turns[-1].turn_seq}"
        topic, summary_text = await self._extract_episode_summary(self_turns, settings)
        if not summary_text:
            return None
        summary_text = sanitize_text_by_settings(summary_text, settings)
        embedding = await self._embedder.embed(summary_text)
        if self._embedder.enabled and embedding is None:
            raise RuntimeError("episode_embedding_failed")
        return EpisodicMemory(
            episode_id=new_id("ep"),
            user_id=user_id,
            conv_id=conv_id,
            subject_scope="self",
            source_turn_range=source_range,
            topic=topic,
            summary=summary_text,
            importance=min(1.0, 0.4 + 0.1 * len(self_turns)),
            embedding=embedding,
            embedding_model=EpisodeEmbedder.MODEL if embedding else "",
            status="active",
            created_at=utcnow(),
        )

    async def _extract_episode_summary(
        self,
        turns: List[TurnRecord],
        settings: MemorySettings,
    ) -> Tuple[str, str]:
        dialogue = "\n".join(
            f"用户: {sanitize_text_by_settings(t.user_msg, settings)}\n助手: {sanitize_text_by_settings(t.assistant_msg, settings)[:200]}"
            for t in turns[-10:]
        )
        if self._client is None:
            topic = self._infer_topic(dialogue)
            snippet = "；".join(sanitize_text_by_settings(t.user_msg, settings)[:50] for t in turns[:3])
            return topic, f"讨论要点：{snippet}"

        prompt = (
            "请将以下健身对话提炼为 1 条跨会话记忆卡片，返回严格 JSON：\n"
            '{"topic": "training|nutrition|general", "summary": "1-2句概括讨论主题、用户采纳决定与关键结论，不超过120字"}\n'
            "不把模型建议写成已采纳决定，不做医学诊断。\n\n"
            f"对话：\n{dialogue}"
        )
        try:
            resp = await asyncio.wait_for(
                self._client.messages.create(
                    model=self._model,
                    max_tokens=256,
                    temperature=0.0,
                    messages=[{"role": "user", "content": prompt}],
                ),
                timeout=20.0,
            )
            if getattr(resp, "stop_reason", None) == "max_tokens":
                return "general", ""
            parsed = _parse_json_object(extract_text_content(resp.content))
            if not parsed or not str(parsed.get("summary") or "").strip():
                return "general", ""
            topic = str(parsed.get("topic") or "general").strip()
            if topic not in {"training", "nutrition", "general"}:
                topic = "general"
            return topic, str(parsed["summary"]).strip()[:200]
        except Exception as ex:
            logger.warning("生成情景卡片失败: %s", type(ex).__name__)
            return "general", ""

    @staticmethod
    def needs_full_rebuild(old_summary: Optional[ConversationSummary]) -> bool:
        return old_summary is not None and old_summary.incremental_count >= SUMMARY_MAX_INCREMENTAL_BEFORE_REBUILD

    @staticmethod
    def _infer_topic(text: str) -> str:
        if any(w in text for w in ("饮食", "蛋白粉", "肌酸", "热量", "碳水", "营养")):
            return "nutrition"
        if any(w in text for w in ("深蹲", "硬拉", "哑铃", "弹力带", "训练", "练背", "配速", "恢复")):
            return "training"
        return "general"

    @staticmethod
    def _deterministic_summary(
        user_id: str,
        conv_id: str,
        old: Optional[ConversationSummary],
        turns: List[TurnRecord],
        settings: MemorySettings,
        upto: int,
        inc_count: int,
        full_rebuild: bool,
    ) -> ConversationSummary:
        topics = list(old.topics) if (old and not full_rebuild) else []
        answered = list(old.answered_questions) if (old and not full_rebuild) else []
        decisions = list(old.decisions) if (old and not full_rebuild) else []
        for t in turns:
            msg = sanitize_text_by_settings(t.user_msg, settings).strip()
            topic = MemoryConsolidator._infer_topic(msg)
            if topic not in topics:
                topics.append(topic)
            if msg and msg not in answered:
                answered.append(msg[:50])
            if any(k in msg for k in ("改用", "不用", "改成", "决定")):
                decisions.append(msg[:50])
        return ConversationSummary(
            conv_id=conv_id,
            user_id=user_id,
            upto_turn_seq=upto,
            incremental_count=inc_count,
            topics=topics[-5:],
            answered_questions=answered[-5:],
            decisions=decisions[-5:],
            open_questions=[],
        )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
