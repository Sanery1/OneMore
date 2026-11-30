"""零 LLM 成本的确定性规则抽取器（身体指标、否定/假设检测、历史翻旧账、纯数值补参）。"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple
import re

from memory.models import MemoryCandidate

# ── 身体指标数值与单位正则 ────────────────────────────────────────────────────
_HEIGHT_CM_RE = re.compile(r"(?:身高\s*[:：是]?\s*)?(\d{3}(?:\.\d+)?)\s*(?:cm|厘米|公分)", re.I)
_HEIGHT_M_RE = re.compile(r"(?:身高\s*[:：是]?\s*)(1\.\d{1,2}|2\.\d{1,2})\s*(?:m|米)", re.I)
_HEIGHT_BARE_RE = re.compile(r"身高\s*[:：是]?\s*(\d{3}(?:\.\d+)?)(?!\s*(?:kg|公斤|斤|岁))")

_WEIGHT_KG_RE = re.compile(r"(?:体重\s*[:：是]?\s*)?(\d{2,3}(?:\.\d+)?)\s*(?:kg|公斤|千克)", re.I)
_WEIGHT_JIN_RE = re.compile(r"(?:体重\s*[:：是]?\s*)?(\d{2,3}(?:\.\d+)?)\s*斤")
_WEIGHT_BARE_RE = re.compile(r"体重\s*[:：是]?\s*(\d{2,3}(?:\.\d+)?)(?!\s*(?:cm|厘米|斤|岁))")
_NON_BODY_WEIGHT_PREFIX_RE = re.compile(
    r"(?:深蹲|硬拉|卧推|推举|划船|弯举|腿举|负重|杠铃|哑铃|壶铃|配重|加重|加到|上到|冲到|拉到|推到|蹲到|"
    r"举到|重量|容量|瘦到|减到|降到|目标|增重到|长到|练到)[^，,。；;！？?!]{0,8}$"
)
_NON_BODY_WEIGHT_SUFFIX_RE = re.compile(
    r"^\s*(?:的)?(?:杠铃|哑铃|壶铃|配重|负重|深蹲|硬拉|卧推|推举|做组|每组|×|x|\*)", re.I
)

_WAIST_RE = re.compile(r"腰围\s*[:：是]?\s*(\d{2,3}(?:\.\d+)?)\s*(?:cm|厘米)?", re.I)
_HIP_RE = re.compile(r"臀围\s*[:：是]?\s*(\d{2,3}(?:\.\d+)?)\s*(?:cm|厘米)?", re.I)
_AGE_RE = re.compile(r"(?:年龄\s*[:：是]?\s*|今年\s*)?(\d{2})\s*岁")
_SEX_MALE_RE = re.compile(r"(?:^|[，,、。\s])(?:我是)?(?:男性|男生|男)(?:[，,、。\s]|$)")
_SEX_FEMALE_RE = re.compile(r"(?:^|[，,、。\s])(?:我是)?(?:女性|女生|女)(?:[，,、。\s]|$)")

# ── 假设/疑问/引用语境检测 ────────────────────────────────────────────────────
_HYPOTHETICAL_RE = re.compile(r"(?:如果|假如|要是|假设|万一|比如|举个例子)")
_TENTATIVE_RE = re.compile(r"(?:在考虑|考虑(?:改|换)?|打算试试|也许|可能想|有点想)")
_QUOTE_RE = re.compile(r"[‘'\"“][^’'\"”]{4,}[’'\"”]")
_DISCUSSION_ONLY_RE = re.compile(
    r"(?:是什么|有什么用|有哪些作用|原理|科普|好不好|有没有用|怎么吃|怎么练|的区别|含义)[？?]?$"
)
_HISTORY_LOOKUP_RE = re.compile(
    r"(?:上次|之前|昨天|前几天|前面|以前|上回).{0,12}(?:推荐|聊过|说过|算的|提过|给的|建议|配速|动作|方案|什么|多少)"
    r"|回查|帮我找一下(?:之前|上次)"
)
_HISTORY_DETAIL_RE = re.compile(
    r"(?:具体|原话|多少|几分几秒|数值|数字|原文).{0,10}(?:上次|之前|昨天|那天|前面)"
    r"|(?:上次|之前|昨天|那天).{0,12}(?:具体|原话|多少|几分几秒|数值|数字|原文)"
)
_SAFETY_DENIAL_RE = re.compile(
    r"(?:我)?(?:没有|没|未)(?:做过|做|发生)?(?:严重.{0,4})?(?P<cond>手术|受伤|伤情|骨折|重伤)|(?P<post>不是术后)|(?P<all>无严重伤情)"
)
_SAFETY_RECOVERED_RE = re.compile(
    r"(?P<cond>(?:ACL|半月板|腰椎|膝盖|肩袖|跟腱)?(?:手术|伤情|伤|膝盖|腰椎|骨折)).{0,8}(?:已经好了|已恢复|完全恢复|康复了)"
)
_SAFETY_REPORT_RE = re.compile(
    r"(?:(?:我|本人|他|她|爸|父亲|妈|母亲)[^，,。；;！？?!]{0,4})?"
    r"(?:刚做完|上个月做完|上周做完|做完|做了|(?<!没)(?<!未)有|上周|上个月|近期|刚)[^，,。；;！？?!]{0,8}"
    r"(?:ACL|半月板|腰椎|膝盖|肩袖|跟腱)?(?:手术|术后|骨折|严重受伤|重伤)"
)

_NUMERIC_REPLY_RE = re.compile(
    r"^[\s，,、。]*(?:(?:身高|体重|腰围|臀围|年龄|男|女|男性|女性|cm|厘米|kg|公斤|斤|岁|米|m|公里|km|分钟|秒|组|次|克|g|ml|\d+(?:\.\d+)?)\s*[，,、。/]?\s*)+$",
    re.I,
)


def is_hypothetical_or_quoted(message: str, evidence: str) -> bool:
    """检查证据片段是否落在假设条件或引号示例语境中。"""
    if not evidence or evidence not in message:
        return True
    idx = message.find(evidence)
    prefix = message[max(0, idx - 8): idx]
    if _HYPOTHETICAL_RE.search(prefix):
        return True
    for q in _QUOTE_RE.finditer(message):
        if q.start() <= idx and idx + len(evidence) <= q.end():
            if re.search(r"研究|分析|这句话|属于什么|示例|例子", message):
                return True
    return False


def is_tentative_context(message: str, evidence: str) -> bool:
    if not evidence or evidence not in message:
        return False
    idx = message.find(evidence)
    window = message[max(0, idx - 6): min(len(message), idx + len(evidence) + 4)]
    return bool(_TENTATIVE_RE.search(window))


def is_numeric_slot_reply(message: str) -> bool:
    """判断本轮消息是否为纯数值/单位补参回复（如“30，男”、“75kg”）。"""
    text = (message or "").strip()
    if not text or len(text) > 40:
        return False
    return bool(_NUMERIC_REPLY_RE.fullmatch(text))


def is_history_query(message: str) -> Tuple[bool, bool]:
    """返回 (是否需要检索情景记忆, 是否需要回查原始对话细节)。"""
    text = (message or "").strip()
    wants_detail = bool(_HISTORY_DETAIL_RE.search(text))
    wants_history = wants_detail or bool(_HISTORY_LOOKUP_RE.search(text))
    return wants_history, wants_detail


def extract_body_metric_candidates(
    message: str,
    subject_id: str = "self",
    *,
    expected_slots: Optional[Set[str]] = None,
) -> List[MemoryCandidate]:
    """
    零 LLM 正则抽取身体指标（天然携带逐字 evidence 与单位换算）。
    当存在活跃身体计算任务缺参（expected_slots）时，支持识别“30，男”“170、80kg”等口语简写补参。
    """
    text = (message or "").strip()
    if not text:
        return []
    out: List[MemoryCandidate] = []
    seen: set = set()
    used_spans: List[Tuple[int, int]] = []

    def _add(metric: str, value: Any, unit: str, match: re.Match):
        if metric in seen:
            return
        ev = match.group(0).strip()
        if is_hypothetical_or_quoted(text, ev):
            return
        seen.add(metric)
        used_spans.append(match.span())
        out.append(MemoryCandidate(
            field="body_metric",
            value={"metric": metric, "value": value},
            stance="observed",
            subject_id=subject_id,
            operation="observe",
            source_type="rule",
            evidence=ev,
            unit=unit,
        ))

    # 身高
    m = _HEIGHT_CM_RE.search(text)
    if m and 100 <= float(m.group(1)) <= 240:
        _add("height_cm", round(float(m.group(1)), 1), "cm", m)
    else:
        m = _HEIGHT_M_RE.search(text)
        if m:
            _add("height_cm", round(float(m.group(1)) * 100, 1), "cm", m)
        else:
            m = _HEIGHT_BARE_RE.search(text)
            if m and 100 <= float(m.group(1)) <= 240:
                _add("height_cm", round(float(m.group(1)), 1), "cm", m)

    # 体重（斤自动换算为 kg；未显式带“体重”时排除训练负重与目标体重，如“深蹲能加到100kg吗”“想瘦到60kg”）
    def _is_non_body_weight(match: re.Match) -> bool:
        ev = match.group(0)
        if "体重" in ev:
            return False
        prefix = text[max(0, match.start() - 12): match.start()]
        suffix = text[match.end(): min(len(text), match.end() + 8)]
        return bool(_NON_BODY_WEIGHT_PREFIX_RE.search(prefix) or _NON_BODY_WEIGHT_SUFFIX_RE.search(suffix))

    weight_found = False
    for m in _WEIGHT_KG_RE.finditer(text):
        val = float(m.group(1))
        if 25 <= val <= 250 and not _is_non_body_weight(m):
            _add("weight_kg", round(val, 1), "kg", m)
            weight_found = True
            break
    if not weight_found:
        for m in _WEIGHT_JIN_RE.finditer(text):
            val = float(m.group(1))
            if 50 <= val <= 500 and not _is_non_body_weight(m):
                _add("weight_kg", round(val / 2.0, 1), "kg", m)
                weight_found = True
                break
    if not weight_found:
        m = _WEIGHT_BARE_RE.search(text)
        if m and 25 <= float(m.group(1)) <= 250:
            _add("weight_kg", round(float(m.group(1)), 1), "kg", m)

    # 腰围 / 臀围
    m = _WAIST_RE.search(text)
    if m and 40 <= float(m.group(1)) <= 200:
        _add("waist_cm", round(float(m.group(1)), 1), "cm", m)
    m = _HIP_RE.search(text)
    if m and 50 <= float(m.group(1)) <= 200:
        _add("hip_cm", round(float(m.group(1)), 1), "cm", m)

    # 年龄（明确带“岁”）
    m = _AGE_RE.search(text)
    if m and 10 <= int(m.group(1)) <= 100:
        _add("age_years", int(m.group(1)), "years", m)

    # 性别（用于公式计算）
    m = _SEX_MALE_RE.search(text)
    if m:
        _add("sex", "male", "", m)
    else:
        m = _SEX_FEMALE_RE.search(text)
        if m:
            _add("sex", "female", "", m)

    # 上下文口语简写补参：仅当存在待补参数的身体计算任务时，按缺失槽位识别裸数字（如“30，男”“他170、80kg”）
    if expected_slots:
        remaining_slots = set(expected_slots) - seen
        if remaining_slots:
            bare_num_re = re.compile(
                r"(?<!\d)(\d{2,3}(?:\.\d+)?)(?!\s*(?:cm|厘米|公分|m|米|kg|公斤|千克|斤|岁|次|组|分钟|分|秒|公里|km|大卡|千卡|kcal|kj|克|g|ml|%))",
                re.I,
            )
            bare_matches = [
                bm for bm in bare_num_re.finditer(text)
                if not any(not (bm.end() <= s or bm.start() >= e) for s, e in used_spans)
            ]
            # 1) 身高（140~230 区间，避免与体重/年龄冲突，如“他170、80kg”）
            if "height_cm" in remaining_slots:
                for bm in bare_matches:
                    val = float(bm.group(1))
                    if 130 <= val <= 230:
                        _add("height_cm", round(val, 1), "cm", bm)
                        remaining_slots.discard("height_cm")
                        break
            # 2) 年龄（整数 10~100，如“30，男”）
            if "age_years" in remaining_slots:
                for bm in bare_matches:
                    if any(not (bm.end() <= s or bm.start() >= e) for s, e in used_spans):
                        continue
                    raw_num = bm.group(1)
                    if "." not in raw_num and 10 <= int(raw_num) <= 100:
                        _add("age_years", int(raw_num), "years", bm)
                        remaining_slots.discard("age_years")
                        break
            # 3) 体重（25~220，且当前只剩体重待补或尚未被占用的合理数字）
            if "weight_kg" in remaining_slots:
                for bm in bare_matches:
                    if any(not (bm.end() <= s or bm.start() >= e) for s, e in used_spans):
                        continue
                    val = float(bm.group(1))
                    if 25 <= val <= 220:
                        _add("weight_kg", round(val, 1), "kg", bm)
                        remaining_slots.discard("weight_kg")
                        break
            # 4) 腰围/臀围（仅当它是唯一剩余数值槽位时才按裸数字填槽，避免歧义）
            numeric_left = remaining_slots - {"sex"}
            if numeric_left == {"waist_cm"}:
                for bm in bare_matches:
                    if any(not (bm.end() <= s or bm.start() >= e) for s, e in used_spans):
                        continue
                    val = float(bm.group(1))
                    if 40 <= val <= 200:
                        _add("waist_cm", round(val, 1), "cm", bm)
                        break
            elif numeric_left == {"hip_cm"}:
                for bm in bare_matches:
                    if any(not (bm.end() <= s or bm.start() >= e) for s, e in used_spans):
                        continue
                    val = float(bm.group(1))
                    if 50 <= val <= 200:
                        _add("hip_cm", round(val, 1), "cm", bm)
                        break

    return out


def extract_rule_safety_candidates(message: str, subject_id: str = "self") -> List[MemoryCandidate]:
    """规则侧安全自述兜底抽取（保证即使意图 LLM 超时，安全自述仍能被捕获钉选）。"""
    text = (message or "").strip()
    if not text:
        return []
    out: List[MemoryCandidate] = []
    excluded_spans: List[Tuple[int, int]] = []

    for m in _SAFETY_DENIAL_RE.finditer(text):
        ev = m.group(0).strip()
        if not is_hypothetical_or_quoted(text, ev):
            if m.group("all"):
                val = "无严重伤情"
            elif m.group("post"):
                val = "手术"
            else:
                val = m.group("cond") or "手术"
            out.append(MemoryCandidate(
                field="safety_flag",
                value=val,
                stance="denied",
                subject_id=subject_id,
                operation="deny",
                source_type="rule",
                evidence=ev,
            ))
            excluded_spans.append(m.span())

    for m in _SAFETY_RECOVERED_RE.finditer(text):
        ev = m.group(0).strip()
        if not is_hypothetical_or_quoted(text, ev):
            out.append(MemoryCandidate(
                field="safety_flag",
                value=m.group("cond") or ev,
                stance="self_recovered",
                subject_id=subject_id,
                operation="recover",
                source_type="rule",
                evidence=ev,
            ))
            excluded_spans.append(m.span())

    for m in _SAFETY_REPORT_RE.finditer(text):
        # 跳过已被否定/康复匹配覆盖的片段（如“没有骨折”不应再触发新伤情报告）
        if any(not (m.end() <= s or m.start() >= e) for s, e in excluded_spans):
            continue
        ev = m.group(0).strip()
        if not is_hypothetical_or_quoted(text, ev):
            # 排除纯概念问句（如“术后风险评估是什么意思”），但不误拦“我刚做完手术，想了解恢复概念”
            if not re.search(r"(?:术后|手术|伤情|损伤).{0,8}(?:是什么意思|科普|概念|定义|研究)", text):
                out.append(MemoryCandidate(
                    field="safety_flag",
                    value=ev,
                    stance="reported",
                    subject_id=subject_id,
                    operation="report",
                    source_type="rule",
                    evidence=ev,
                    severity="post_surgery" if "手术" in ev or "术后" in ev else "severe_injury",
                ))
    return out


def extract_rule_profile_candidates(message: str, subject_id: str = "self") -> List[MemoryCandidate]:
    """规则侧高确定性显式偏好/器械/目标抽取（仅在意图 LLM 降级/缺失时作为兜底启用）。"""
    text = (message or "").strip()
    if not text:
        return []
    out: List[MemoryCandidate] = []
    is_question_about_usage = bool(re.search(r"(?:怎么练|怎么做|怎么用|好不好|有什么用|是什么)", text))

    # 明确否定器械（“不用哑铃了”、“卖了哑铃”）
    for m in re.finditer(r"(?:不用|不再用|卖了|卖掉|不练|不要)\s*(哑铃|杠铃|弹力带|壶铃|自重|大型器械)", text):
        ev = m.group(0)
        if not is_hypothetical_or_quoted(text, ev):
            out.append(MemoryCandidate(
                field="equipment",
                value=m.group(1),
                stance="rejects",
                subject_id=subject_id,
                operation="reject",
                source_type="rule",
                evidence=ev,
            ))

    # 明确改用/拥有器械（排除“用哑铃怎么练胸？”等提问句与否定前缀）
    for m in re.finditer(r"(?:改用|换成|换用|买了|我有|也有|还有|只有|(?<!不)(?<!没)用)\s*(哑铃|杠铃|弹力带|壶铃|自重|大型器械)", text):
        ev = m.group(0)
        if m.start() > 0 and text[m.start() - 1] in ("不", "没"):
            continue
        if is_question_about_usage and ev.startswith("用"):
            continue
        if not is_hypothetical_or_quoted(text, ev) and not _DISCUSSION_ONLY_RE.search(text):
            out.append(MemoryCandidate(
                field="equipment",
                value=m.group(1),
                stance="owns",
                subject_id=subject_id,
                operation="add",
                source_type="rule",
                evidence=ev,
            ))

    # 明确目标（排除“不想增肌”等否定前缀，防止顶掉后面的“想减脂”）
    for m in re.finditer(r"(?:改成|改为|改|(?<!不)(?<!没)想|目标是|(?<!不)(?<!没)想要|准备)\s*(减脂|增肌|力量|耐力)", text):
        ev = m.group(0)
        if not is_hypothetical_or_quoted(text, ev):
            out.append(MemoryCandidate(
                field="primary_goal",
                value=m.group(1),
                stance="wants",
                subject_id=subject_id,
                operation="set",
                source_type="rule",
                evidence=ev,
                tentative=is_tentative_context(text, ev),
            ))

    # 明确经验（必须带自述前缀，避免“买了一本新手减脂的书”误抽）
    for m in re.finditer(r"(?:(?:我是|属于)\s*(新手|初学者)|(刚开始训练|有训练经验))", text):
        val = m.group(1) or m.group(2)
        ev = m.group(0)
        if val and not is_hypothetical_or_quoted(text, ev):
            out.append(MemoryCandidate(
                field="experience",
                value=val,
                stance="owns",
                subject_id=subject_id,
                operation="set",
                source_type="rule",
                evidence=ev,
            ))

    return out
