"""会话中的业务字段；只继承已提取的信息，不把字段齐全视为身份核验。"""
import re


def merge_state(previous, entities, intent_group, message, request_id):
    previous = previous if isinstance(previous, dict) else {}
    domain = "fitness" if intent_group in {"fitness_general", "training", "nutrition"} else intent_group
    neutral = domain in {"greeting", "feedback", "other", "escalation"}
    old = previous.get("entities", {})
    sources = previous.get("sources", {})
    old = old if isinstance(old, dict) else {}
    sources = sources if isinstance(sources, dict) else {}
    new_task = bool(re.search(r"(?:换个|新的|另一个)(?:问题|话题)|开始新话题", message))
    if neutral:
        domain = "general" if new_task else previous.get("domain", "general")
    keep = not new_task and (neutral or domain == previous.get("domain"))
    allowed = {"goal", "exercise_name", "equipment", "experience", "food_name", "supplement_name"}
    merged = {key: list(value) for key, value in old.items() if key in allowed and isinstance(value, list)} if keep else {}
    origins = {key: value for key, value in sources.items() if key in allowed} if keep else {}
    for key, value in entities.items():
        if key not in allowed:
            continue
        if value:
            merged[key] = list(value)
            origins[key] = request_id
        else:
            merged.setdefault(key, [])
    for key, values in merged.items():
        corrected = [v for v in values if not re.search(r"(?:不是|没有|没用|不用|不再)\s*" + re.escape(v), message)]
        if corrected != values:
            merged[key] = corrected
            origins[key] = request_id
    return {"domain": domain,
            "entities": merged, "sources": origins}
